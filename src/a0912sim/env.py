"""Peg-in-hole environment: 20 Hz joint-position control on top of a 500 Hz MuJoCo simulation.

Action (7,): 6 absolute joint targets [rad] + gripper command in [0, 1] (0 = open, 1 = closed).
Observation: dict with joint state, gripper opening, camera images, and the simulation time at
which the joint state was read and at which each image was rendered (needed for latency tests).
"""
from dataclasses import dataclass

import mujoco
import numpy as np

from . import robot as R
from .scene import FRONT_CAM, IMG_SIZE, WRIST_CAM, compile_scene
from .task import Layout, SuccessTracker, TaskConfig, peg_hole_errors, sample_layout

CONTROL_HZ = 20
VEL_SCALE = 0.5          # commanded joint speed is capped at 50 % of the URDF velocity limit


@dataclass
class TaskState:
    depth: float
    axis_err: float
    tilt_deg: float
    peg_pos: np.ndarray
    peg_lifted: bool
    success: bool


class PegInHoleEnv:
    def __init__(self, cfg: TaskConfig = TaskConfig(), render: bool = True,
                 img_size: int = IMG_SIZE, cameras=(FRONT_CAM, WRIST_CAM)):
        self.cfg = cfg
        self.m, self.d = compile_scene(cfg)
        self.dt = 1.0 / CONTROL_HZ
        self.n_sub = int(round(self.dt / self.m.opt.timestep))
        self.cameras = list(cameras)
        self.renderer = mujoco.Renderer(self.m, img_size, img_size) if render else None
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in R.ARM_JOINTS])
        self.dadr = np.array([m.jnt_dofadr[m.joint(j).id] for j in R.ARM_JOINTS])
        self.arm_act = np.array([m.actuator(a).id for a in R.ARM_ACTUATORS])
        self.grip_act = m.actuator(R.GRIPPER_ACTUATOR).id
        self.grip_jadr = m.jnt_qposadr[m.joint("gripper/right_driver_joint").id]
        self.peg_qadr = m.jnt_qposadr[m.joint("peg_free").id]
        self.peg_body = m.body("peg").id
        self.hole_site = m.site("hole_top").id
        self.tcp_site = m.site(R.TCP_SITE).id
        self.max_dq = R.URDF_VELOCITY * VEL_SCALE * self.dt
        self.layout: Layout | None = None
        self.tracker = SuccessTracker(cfg)
        self.steps = 0

    # ------------------------------------------------------------------ reset / step
    def reset(self, seed: int | None = None, layout: Layout | None = None) -> dict:
        self.layout = layout if layout is not None else sample_layout(self.cfg, seed)
        m, d, L = self.m, self.d, self.layout
        mujoco.mj_resetData(m, d)
        d.qpos[self.qadr] = R.HOME
        d.ctrl[self.arm_act] = R.HOME
        d.ctrl[self.grip_act] = R.GRIPPER_OPEN
        d.qpos[self.peg_qadr:self.peg_qadr + 3] = [*L.peg_xy, self.cfg.peg_height / 2 + 1e-4]
        d.qpos[self.peg_qadr + 3:self.peg_qadr + 7] = yaw_quat(L.peg_yaw)
        d.mocap_pos[0] = [*L.hole_xy, 0.0]
        d.mocap_quat[0] = yaw_quat(L.hole_yaw)
        mujoco.mj_forward(m, d)
        for _ in range(int(0.2 / m.opt.timestep)):   # let the peg settle on the table
            mujoco.mj_step(m, d)
        d.time = 0.0
        self.tracker = SuccessTracker(self.cfg)
        self.steps = 0
        return self.observe()

    def step(self, action: np.ndarray) -> dict:
        action = np.asarray(action, float)
        prev = self.d.ctrl[self.arm_act].copy()
        target = prev + np.clip(action[:6] - prev, -self.max_dq, self.max_dq)
        lo, hi = self.m.actuator_ctrlrange[self.arm_act].T
        target = np.clip(target, lo, hi)
        grip = float(np.clip(action[6], 0.0, 1.0)) * R.GRIPPER_CLOSED
        for k in range(1, self.n_sub + 1):
            self.d.ctrl[self.arm_act] = prev + (k / self.n_sub) * (target - prev)
            self.d.ctrl[self.grip_act] = grip
            mujoco.mj_step(self.m, self.d)
        self.steps += 1
        ts = self.task_state()
        self.tracker.update(ts.depth, ts.axis_err, self.dt)
        return self.observe()

    # ------------------------------------------------------------------ observation
    def joint_state(self) -> dict:
        return {
            "qpos": self.d.qpos[self.qadr].copy(),
            "qvel": self.d.qvel[self.dadr].copy(),
            "gripper": np.array([self.d.qpos[self.grip_jadr] / 0.8]),   # 0 open .. 1 closed
            "ctrl": np.r_[self.d.ctrl[self.arm_act], self.d.ctrl[self.grip_act] / 255.0],
            "t_state": float(self.d.time),
        }

    def render(self, cam: str) -> np.ndarray:
        self.renderer.update_scene(self.d, cam)
        return self.renderer.render().copy()

    def observe(self) -> dict:
        obs = self.joint_state()
        if self.renderer is not None:
            for cam in self.cameras:
                obs[f"img_{cam}"] = self.render(cam)
                obs[f"t_{cam}"] = float(self.d.time)
        return obs

    # ------------------------------------------------------------------ task info
    def task_state(self) -> TaskState:
        d = self.d
        pos = d.xpos[self.peg_body].copy()
        mat = d.xmat[self.peg_body].reshape(3, 3)
        hole = d.site_xpos[self.hole_site]
        depth, axis_err, tilt = peg_hole_errors(pos, mat, hole, self.cfg.peg_height)
        return TaskState(depth, axis_err, tilt, pos,
                         peg_lifted=bool(pos[2] > self.cfg.peg_height / 2 + 0.02),
                         success=self.tracker.success)

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.d.site_xpos[self.tcp_site].copy(),
                self.d.site_xmat[self.tcp_site].reshape(3, 3).copy())

    @property
    def time(self) -> float:
        return float(self.d.time)


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
