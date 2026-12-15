"""Peg-in-hole task definition: geometry, randomisation ranges and the numeric success test."""
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class TaskConfig:
    # Peg: square cross-section, stands upright on the table at reset.
    peg_width: float = 0.025          # m (25 mm)
    peg_height: float = 0.070         # m
    peg_mass: float = 0.05            # kg — the Menagerie 2F-85 actuator is limited to 5 N
    # Hole fixture: square through-hole in a 100 x 100 x 40 mm block.
    clearance: float = 0.003          # hole width - peg width (total, i.e. 1.5 mm per side)
    fixture_size: float = 0.100
    fixture_height: float = 0.040

    # Nominal positions in the robot base frame (robot faces +x) and uniform randomisation.
    peg_xy: tuple = (0.55, -0.15)
    hole_xy: tuple = (0.55, 0.15)
    xy_range: float = 0.05            # +-5 cm in x and y for both peg and hole
    peg_yaw_range: float = np.deg2rad(30)
    hole_yaw_range: float = np.deg2rad(15)

    # Success: insertion depth >= 20 mm and axis offset <= 3 mm, held for 1 s.
    success_depth: float = 0.020
    success_axis_err: float = 0.003
    success_hold: float = 1.0         # s
    max_episode_time: float = 20.0    # s

    # Wrist camera mount (scene.WRIST_MOUNTS). "back": models 1-3, "side": final camera study (DECISIONS D35).
    wrist_mount: str = "back"

    @property
    def hole_width(self) -> float:
        return self.peg_width + self.clearance


# Seed ranges never overlap: demonstrations use seeds from 0, evaluation uses 10000-10049.
TRAIN_SEED_START = 0
EVAL_SEED_START = 10_000
EVAL_EPISODES = 50


@dataclass
class Layout:
    """One sampled initial configuration (fully determined by the seed)."""
    peg_xy: np.ndarray
    peg_yaw: float
    hole_xy: np.ndarray
    hole_yaw: float
    seed: int = -1
    extra: dict = field(default_factory=dict)


def sample_layout(cfg: TaskConfig, seed: int) -> Layout:
    rng = np.random.default_rng(seed)
    r = cfg.xy_range
    return Layout(
        peg_xy=np.array(cfg.peg_xy) + rng.uniform(-r, r, 2),
        peg_yaw=float(rng.uniform(-cfg.peg_yaw_range, cfg.peg_yaw_range)),
        hole_xy=np.array(cfg.hole_xy) + rng.uniform(-r, r, 2),
        hole_yaw=float(rng.uniform(-cfg.hole_yaw_range, cfg.hole_yaw_range)),
        seed=seed,
    )


class SuccessTracker:
    """Counts how long the success condition has held continuously."""

    def __init__(self, cfg: TaskConfig):
        self.cfg = cfg
        self.held = 0.0
        self.success = False
        self.max_depth = 0.0

    def update(self, depth: float, axis_err: float, dt: float) -> bool:
        ok = depth >= self.cfg.success_depth and axis_err <= self.cfg.success_axis_err
        self.held = self.held + dt if ok else 0.0
        self.max_depth = max(self.max_depth, depth)
        if self.held >= self.cfg.success_hold:
            self.success = True
        return self.success


def peg_hole_errors(peg_center: np.ndarray, peg_mat: np.ndarray, hole_top: np.ndarray,
                    peg_height: float) -> tuple[float, float, float]:
    """Return (depth, axis_err, tilt_deg).

    depth    : how far the peg's bottom face centre is below the hole's top plane (m, >0 = inside)
    axis_err : horizontal distance between the peg axis and the hole axis at the hole's top plane (m)
    tilt_deg : angle between the peg axis and the vertical
    """
    axis = peg_mat[:, 2]
    if axis[2] < 0:
        axis = -axis
    bottom = peg_center - axis * peg_height / 2
    depth = float(hole_top[2] - bottom[2])
    tilt = float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))
    if tilt < 60:
        # point on the peg axis at the height of the hole's top plane
        p = bottom + axis * (hole_top[2] - bottom[2]) / axis[2]
        axis_err = float(np.linalg.norm(p[:2] - hole_top[:2]))
    else:  # peg lying down: the axis never crosses the plane near the hole; use the centre offset
        axis_err = float(np.linalg.norm(peg_center[:2] - hole_top[:2]))
    return depth, axis_err, tilt
