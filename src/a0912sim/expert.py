"""Scripted expert for peg-in-hole (uses privileged simulator state: the true peg / hole pose).

The policy that imitates it only sees camera images and joint states.

Phases: approach -> descend -> close -> lift -> transport -> align -> insert -> release -> retreat -> wait
Each phase is a min-jerk Cartesian segment of the TCP; joint targets come from IK every 50 ms,
starting from the previous target, so the elbow-up / wrist branch of HOME is kept.
During `transport`, `align` and `insert` the target is recomputed every step from the measured
peg-in-hand offset, so small slips in the grasp are corrected (closed loop on the true state).
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from .env import CONTROL_HZ, PegInHoleEnv
from .ik import IK, down_mat, grasp_yaw

PHASES = ["approach", "descend", "close", "lift", "transport", "align", "insert", "release",
          "retreat", "wait", "reopen", "turn", "reclose", "settle"]     # the last four only with regrasp=True
NOISY_PHASES = {"approach", "lift", "transport", "align"}   # free-space motion only


class NoiseInjector:
    """DART-style noise: the *executed* joint targets get a slowly varying (AR(1)) offset while the
    *recorded* label stays the clean expert target. Because the expert re-solves IK toward its
    path every step, the labels in perturbed states are corrective actions."""

    def __init__(self, sigma_deg: float, rho: float = 0.8, seed: int = 0):
        self.sigma = np.deg2rad(sigma_deg)
        self.rho = rho
        self.rng = np.random.default_rng(seed)
        self.n = np.zeros(6)

    def __call__(self, action: np.ndarray, phase: str) -> np.ndarray:
        if self.sigma == 0 or phase not in NOISY_PHASES:
            self.n *= self.rho              # decay smoothly instead of jumping back
            return action if self.sigma == 0 else np.r_[action[:6] + self.n, action[6]]
        self.n = self.rho * self.n + np.sqrt(1 - self.rho**2) * self.rng.normal(0, self.sigma, 6)
        return np.r_[action[:6] + self.n, action[6]]


@dataclass
class ExpertParams:
    grasp_below_top: float = 0.018   # pinch point this far below the peg top
    pregrasp_height: float = 0.10    # above the grasp pose
    transport_clear: float = 0.05    # peg bottom this far above the fixture top while moving
    align_height: float = 0.008      # peg bottom this far above the hole before inserting
    insert_depth: float = 0.025      # push the peg bottom this far below the hole top, then release
    insert_speed: float = 0.02       # m/s
    cruise_speed: float = 0.20       # m/s for free-space motions
    min_seg_time: float = 0.8        # s
    close_time: float = 0.5
    release_time: float = 0.4
    retreat_height: float = 0.10
    # Variation that makes the demos show corrections (0 = the original, precise expert).
    grasp_offset: float = 0.0        # grasp point shifted by up to this much in x and y (m)
    approach_offset: float = 0.0     # approach ends 5 mm .. this far off the pre-grasp point (m); descend corrects
    # Grasp orientation: the square peg can be held every 90 deg. 0 = the wrist yaw closest to HOME (fingers close
    # along world x); 90 = fingers close along world y, the direction of the approach motion, so an over- or
    # undershoot of the approach is pushed out by the closing fingers instead of staying as an in-hand offset.
    grasp_turn_deg: float = 0.0
    # Regrasp: close and lift the peg a little (hanging between the pads it centres along the closing axis), set it
    # down and open, turn the wrist 90 deg, close again (centres the other axis). Closing on the table alone does not
    # centre the peg: friction holds its base, it only tilts, and springs back when the fingers open.
    regrasp: bool = False
    settle_lift: float = 0.015       # m, lift height for the centring step of the regrasp
    transport_offset: float = 0.0    # transport ends 5 mm .. this far off the hole axis (m); align then corrects


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def wrap_quarter(a: float) -> float:
    """Wrap an angle to [-45, 45) deg — the square peg is symmetric every 90 deg."""
    return float((a + np.pi / 4) % (np.pi / 2) - np.pi / 4)


def yaw_of(mat: np.ndarray) -> float:
    return float(np.arctan2(mat[1, 0], mat[0, 0]))


class ScriptedExpert:
    def __init__(self, env: PegInHoleEnv, params: ExpertParams = ExpertParams()):
        self.env = env
        self.p = params
        self.ik = IK(env.m)
        self.phase = "idle"
        self.ik_fail = 0

    # ---------------------------------------------------------------- helpers
    def _tcp_yaw(self) -> float:
        # tool yaw relative to HOME: tool y-axis = Rz(yaw) @ (-x)
        _, mat = self.env.tcp_pose()
        y = mat[:, 1]
        return float(np.arctan2(-y[1], -y[0]))

    def _peg_pose(self):
        d, b = self.env.d, self.env.peg_body
        return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()

    def _seg_time(self, a: np.ndarray, b: np.ndarray, speed: float) -> float:
        return max(self.p.min_seg_time, float(np.linalg.norm(b - a)) / speed)

    def _ik(self, q_prev, pos, yaw):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, down_mat(yaw).flatten())
        q, ok, *_ = self.ik.solve(q_prev, pos, quat, iters=60)
        self.ik_fail += int(not ok)
        return q

    def _segment(self, p0, yaw0, p1_fn, yaw1_fn, T, grip):
        """Yield actions along a min-jerk segment. p1_fn / yaw1_fn are re-evaluated every step
        (closed loop); for open-loop segments they return constants."""
        n = max(1, int(round(T * CONTROL_HZ)))
        q = self.env.d.ctrl[self.env.arm_act].copy()
        for k in range(1, n + 1):
            s = min_jerk(k / n)
            p1, y1 = p1_fn(), yaw1_fn()
            pos = p0 + s * (p1 - p0)
            yaw = yaw0 + s * (y1 - yaw0)
            q = self._ik(q, pos, yaw)
            yield np.r_[q, grip]

    def _hold(self, T, grip):
        q = self.env.d.ctrl[self.env.arm_act].copy()
        for _ in range(max(1, int(round(T * CONTROL_HZ)))):
            yield np.r_[q, grip]

    # ---------------------------------------------------------------- plan
    def actions(self):
        """Generator of actions (7,) for the current episode. Sets self.phase."""
        env, p, cfg = self.env, self.p, self.env.cfg
        hole_top = env.d.site_xpos[env.hole_site].copy()
        hole_yaw = env.layout.hole_yaw

        rng = np.random.default_rng(10_000_019 + env.layout.seed)      # per-episode, reproducible
        g_off = rng.uniform(-p.grasp_offset, p.grasp_offset, 2) if p.grasp_offset > 0 else np.zeros(2)
        def disk(r_max):       # random horizontal offset, 5 mm .. r_max
            if r_max <= 0:
                return np.zeros(3)
            ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(0.005, r_max)
            return np.array([rad * np.cos(ang), rad * np.sin(ang), 0.0])
        t_off = disk(p.transport_offset)
        a_off = disk(p.approach_offset)
        self.variation = {"grasp_offset_mm": (g_off * 1e3).round(2).tolist(),
                          "approach_offset_mm": (a_off[:2] * 1e3).round(2).tolist(),
                          "transport_offset_mm": (t_off[:2] * 1e3).round(2).tolist()}

        peg_pos, peg_mat = self._peg_pose()
        g_yaw = grasp_yaw(yaw_of(peg_mat)) + np.deg2rad(p.grasp_turn_deg)
        top = peg_pos + [0, 0, cfg.peg_height / 2]
        grasp = top - [0, 0, p.grasp_below_top] + [g_off[0], g_off[1], 0]
        pre = grasp + [0, 0, p.pregrasp_height]

        tcp0, _ = env.tcp_pose()
        y0 = self._tcp_yaw()
        self.phase = "approach"
        yield from self._segment(tcp0, y0, lambda: pre + a_off, lambda: g_yaw,
                                 self._seg_time(tcp0, pre + a_off, p.cruise_speed), 0.0)
        self.phase = "descend"
        d0 = env.tcp_pose()[0] if p.approach_offset > 0 else pre   # with an approach offset, correct from where we are
        yield from self._segment(d0, g_yaw, lambda: grasp, lambda: g_yaw,
                                 self._seg_time(d0, grasp, p.cruise_speed / 2), 0.0)
        self.phase = "close"
        yield from self._hold(p.close_time, 1.0)
        if p.regrasp:
            self.phase = "settle"
            up = grasp + [0, 0, p.settle_lift]
            yield from self._segment(grasp, g_yaw, lambda: up, lambda: g_yaw, p.min_seg_time / 2, 1.0)
            yield from self._segment(up, g_yaw, lambda: grasp, lambda: g_yaw, p.min_seg_time / 2, 1.0)
            self.phase = "reopen"
            yield from self._hold(p.release_time, 0.0)
            g_yaw2 = g_yaw - np.pi / 2 if g_yaw >= 0 else g_yaw + np.pi / 2    # turn toward the smaller wrist angle
            self.phase = "turn"
            yield from self._segment(grasp, g_yaw, lambda: grasp, lambda: g_yaw2, p.min_seg_time, 0.0)
            g_yaw = g_yaw2
            self.phase = "reclose"
            yield from self._hold(p.close_time, 1.0)

        # Lift so that the peg bottom clears the fixture top by transport_clear.
        lift_z = hole_top[2] + p.transport_clear + (grasp[2] - (top[2] - cfg.peg_height))
        lift = np.array([grasp[0], grasp[1], lift_z])
        self.phase = "lift"
        yield from self._segment(grasp, g_yaw, lambda: lift, lambda: g_yaw,
                                 self._seg_time(grasp, lift, p.cruise_speed / 2), 1.0)

        # From here on the target depends on where the peg actually sits in the hand.
        def in_hand():
            tcp, rt = env.tcp_pose()
            pp, pm = self._peg_pose()
            off_tool = rt.T @ (pp - tcp)                     # peg centre in the tool frame
            dyaw = wrap_quarter(yaw_of(pm) - self._tcp_yaw())  # peg yaw relative to the tool
            return off_tool, dyaw

        def target(bottom_above_hole: float):
            off_tool, dyaw = in_hand()
            yaw = hole_yaw - dyaw
            yaw = yaw + np.round((self._tcp_yaw() - yaw) / (np.pi / 2)) * (np.pi / 2)
            r = down_mat(yaw)
            peg_c = hole_top + [0, 0, bottom_above_hole + cfg.peg_height / 2]
            return peg_c - r @ off_tool, yaw

        def above():   # transport aims at a point off the hole axis by t_off; the align phase corrects it
            pos, yaw = target(p.transport_clear)
            return pos + t_off, yaw
        self.phase = "transport"
        t_pos, t_yaw = above()
        yield from self._segment(lift, g_yaw, lambda: above()[0], lambda: above()[1],
                                 self._seg_time(lift, t_pos, p.cruise_speed), 1.0)
        self.phase = "align"
        a_pos, a_yaw = target(p.align_height)
        cur, _ = env.tcp_pose()
        yield from self._segment(cur, self._tcp_yaw(), lambda: target(p.align_height)[0],
                                 lambda: target(p.align_height)[1],
                                 self._seg_time(cur, a_pos, p.cruise_speed / 4), 1.0)
        self.phase = "insert"
        cur, _ = env.tcp_pose()
        T = (p.align_height + p.insert_depth) / p.insert_speed
        yield from self._segment(cur, self._tcp_yaw(), lambda: target(-p.insert_depth)[0],
                                 lambda: target(-p.insert_depth)[1], T, 1.0)
        self.phase = "release"
        yield from self._hold(p.release_time, 0.0)
        self.phase = "retreat"
        cur, _ = env.tcp_pose()
        up = cur + [0, 0, p.retreat_height]
        y_now = self._tcp_yaw()
        yield from self._segment(cur, y_now, lambda: up, lambda: y_now,
                                 self._seg_time(cur, up, p.cruise_speed / 2), 0.0)
        self.phase = "wait"
        while True:
            yield from self._hold(0.05, 0.0)
