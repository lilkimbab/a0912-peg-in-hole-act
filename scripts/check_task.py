"""Unit-check the numeric success condition by placing the peg by hand in known states.

Each case sets the peg pose directly, simulates 1.5 s with the gripper open and away, and
compares the success flag with the expected answer.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.env import PegInHoleEnv, yaw_quat  # noqa: E402


def quat_tilt_yaw(tilt_deg: float, yaw: float) -> np.ndarray:
    qt = np.array([np.cos(np.radians(tilt_deg) / 2), np.sin(np.radians(tilt_deg) / 2), 0, 0])
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, yaw_quat(yaw), qt)
    return out


def run_case(env: PegInHoleEnv, name, dz_bottom, dxy=(0.0, 0.0), tilt=0.0, expect=False):
    """dz_bottom: height of the peg bottom relative to the hole's top face (negative = inside)."""
    env.reset(seed=123)
    cfg, d, m = env.cfg, env.d, env.m
    hole = d.site_xpos[env.hole_site].copy()
    yaw = env.layout.hole_yaw
    center = hole + [dxy[0], dxy[1], dz_bottom + cfg.peg_height / 2]
    d.qpos[env.peg_qadr:env.peg_qadr + 3] = center
    d.qpos[env.peg_qadr + 3:env.peg_qadr + 7] = quat_tilt_yaw(tilt, yaw)
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    q = env.d.ctrl[env.arm_act].copy()
    for _ in range(30):                              # 1.5 s, robot holds HOME, gripper open
        env.step(np.r_[q, 0.0])
    ts = env.task_state()
    return {"case": name, "expect": expect, "success": ts.success, "ok": ts.success == expect,
            "depth_mm": round(ts.depth * 1e3, 2), "axis_err_mm": round(ts.axis_err * 1e3, 2),
            "tilt_deg": round(ts.tilt_deg, 2)}


def main():
    env = PegInHoleEnv(render=False)
    c = env.cfg
    cases = [
        run_case(env, "fully inserted (rests on table)", -c.fixture_height + 0.0005, expect=True),
        run_case(env, "inserted 25 mm, held by nothing -> slides to the bottom", -0.025, expect=True),
        run_case(env, "resting on top of the fixture (missed hole)", 0.001, dxy=(0.03, 0.0), expect=False),
        run_case(env, "peg standing on the table next to the fixture", -c.fixture_height + 0.0005,
                 dxy=(0.12, 0.0), expect=False),
        run_case(env, "dropped at the hole edge, tilted 25 deg (falls over)", 0.0, dxy=(0.006, 0.0),
                 tilt=25, expect=False),
    ]
    for r in cases:
        print(("PASS " if r["ok"] else "FAIL ") + json.dumps(r, ensure_ascii=False))
    out = ROOT / "report" / "task_check.json"
    out.write_text(json.dumps(cases, indent=2, ensure_ascii=False))
    assert all(r["ok"] for r in cases), "success condition does not behave as expected"


if __name__ == "__main__":
    main()
