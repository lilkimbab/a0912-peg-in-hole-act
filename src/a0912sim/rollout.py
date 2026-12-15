"""Episode loop shared by expert evaluation, data collection and policy evaluation."""
from dataclasses import dataclass, field

import numpy as np

from .env import PegInHoleEnv

FAILURE_TYPES = ["success", "grasp_fail", "dropped", "misaligned", "jammed", "timeout"]


@dataclass
class EpisodeResult:
    seed: int
    success: bool
    outcome: str
    steps: int
    time_s: float
    max_depth_mm: float
    final_depth_mm: float
    final_axis_err_mm: float
    final_tilt_deg: float
    ever_lifted: bool
    info: dict = field(default_factory=dict)


def classify(success, ever_lifted, depth, axis_err, tilt) -> str:
    """Failure type from the final peg state and whether it was ever lifted.

    grasp_fail : the peg was never lifted off the table
    dropped    : lifted, but ends lying down or far (> 20 mm) from the hole axis
    misaligned : ends near the hole (<= 20 mm) but not inside (depth < 0)
    jammed     : partly inside (0 <= depth < 20 mm), i.e. stuck in the hole
    timeout    : anything else that did not satisfy the success condition in time
    """
    if success:
        return "success"
    if not ever_lifted:
        return "grasp_fail"
    if tilt > 60 or axis_err > 0.020:
        return "dropped"
    if depth < 0:
        return "misaligned"
    if depth < 0.020:
        return "jammed"
    return "timeout"


def run_episode(env: PegInHoleEnv, seed: int, act_fn, max_time: float | None = None,
                on_step=None, stop_on_success: bool = True) -> EpisodeResult:
    """act_fn(obs, t) -> action (7,). on_step(obs, action, env) is called before each env.step."""
    obs = env.reset(seed=seed)
    max_steps = int(round((max_time or env.cfg.max_episode_time) / env.dt))
    ever_lifted, max_depth = False, -np.inf
    k = 0
    for k in range(max_steps):
        action = act_fn(obs, k)
        if on_step is not None:
            on_step(obs, action, env)
        obs = env.step(action)
        ts = env.task_state()
        ever_lifted |= ts.peg_lifted
        max_depth = max(max_depth, ts.depth)
        if stop_on_success and ts.success:
            break
    ts = env.task_state()
    return EpisodeResult(
        seed=seed, success=ts.success,
        outcome=classify(ts.success, ever_lifted, ts.depth, ts.axis_err, ts.tilt_deg),
        steps=k + 1, time_s=(k + 1) * env.dt, max_depth_mm=max_depth * 1e3,
        final_depth_mm=ts.depth * 1e3, final_axis_err_mm=ts.axis_err * 1e3,
        final_tilt_deg=ts.tilt_deg, ever_lifted=ever_lifted)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson score interval for a success rate k / n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(c - h), float(c + h)


class StepLog:
    """Per-step ground-truth state for failure analysis (read-only; does not change the rollout)."""

    def __init__(self):
        self.rows = []

    def __call__(self, obs, action, env):
        d = env.d
        ts = env.task_state()
        tcp, _ = env.tcp_pose()
        self.rows.append(np.concatenate([[env.time], obs["qpos"], action, d.xpos[env.peg_body],
                                         d.xquat[env.peg_body], tcp, [ts.depth, ts.axis_err, ts.tilt_deg]]))

    def arrays(self, seed, env):
        L = env.layout
        return {f"seed{seed}_steps": np.asarray(self.rows, dtype=np.float32),
                f"seed{seed}_layout": np.array([*L.peg_xy, L.peg_yaw, *L.hole_xy, L.hole_yaw], dtype=np.float64)}


STEP_COLUMNS = (["t"] + [f"q{i}" for i in range(1, 7)] + [f"a{i}" for i in range(1, 7)] + ["a_grip"]
                + ["peg_x", "peg_y", "peg_z", "peg_qw", "peg_qx", "peg_qy", "peg_qz", "tcp_x", "tcp_y", "tcp_z",
                   "depth", "axis_err", "tilt_deg"])

