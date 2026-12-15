"""Choose the wrist camera mount: for candidate poses (gripper-base frame), how many pixels does the fixture
move relative to the peg in the 128 px image when the held peg is 6 mm off the hole axis along world x / y?

Starts from the expert's pose just before insertion (peg bottom 8 mm above the hole) for a few seeds.

    uv run python scripts/compare_wrist_mounts.py        # -> report/eval/wrist_mount_candidates.json
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.env import PegInHoleEnv  # noqa: E402
from a0912sim.expert import ScriptedExpert  # noqa: E402
from a0912sim.scene import WRIST_MOUNTS, look_at_quat  # noqa: E402

# z toward the fingertips (pinch point at z = 0.145), fingers close along y
CANDIDATES = {
    "back (models 1-3)": WRIST_MOUNTS["back"],
    "side, level with the gripper body": {"pos": [0.0, 0.095, 0.0], "target": [0, 0, 0.19], "up": (0, 1, 0), "fovy": 75},
    "side, 8 cm down": {"pos": [0.0, 0.10, 0.08], "target": [0, 0, 0.215], "up": (0, 1, 0), "fovy": 75},
    "side, 12 cm down (chosen)": WRIST_MOUNTS["side"],
    "corner +x+y, 7 cm down": {"pos": [0.075, 0.075, 0.07], "target": [0, 0, 0.215], "up": (1, 0, 0), "fovy": 75},
    "corner -x+y, 7 cm down": {"pos": [-0.075, 0.075, 0.07], "target": [0, 0, 0.215], "up": (1, 0, 0), "fovy": 75},
}
SEEDS = (10002, 10005, 10008)


def rel(img):
    i = img.astype(int)
    r, g, b = i[..., 0], i[..., 1], i[..., 2]
    blue, red = (b > r + 60) & (b > g + 20), (r > g + 60) & (r > b + 60)
    if blue.sum() < 20 or red.sum() < 20:
        return None                                  # peg or fixture hidden (e.g. behind a finger)
    c = lambda m: np.array([np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()])  # noqa: E731
    return c(blue) - c(red)


def main():
    env = PegInHoleEnv(render=True)
    cid = env.m.camera("wrist").id

    def view(mount):
        env.m.cam_pos[cid] = mount["pos"]
        env.m.cam_quat[cid] = look_at_quat(mount["pos"], mount["target"], up=mount["up"])
        env.m.cam_fovy[cid] = mount["fovy"]
        mujoco.mj_forward(env.m, env.d)
        return rel(env.render("wrist"))

    shifts = {k: {"x": [], "y": []} for k in CANDIDATES}
    for seed in SEEDS:
        for axis, d in [("x", [0.006, 0, 0]), ("y", [0, 0.006, 0])]:
            expert = ScriptedExpert(env)
            env.reset(seed=seed)
            gen = expert.actions()
            while expert.phase != "insert":
                env.step(next(gen))
            before = {k: view(m) for k, m in CANDIDATES.items()}
            J = np.zeros((3, env.m.nv))
            mujoco.mj_jacSite(env.m, env.d, J, None, env.m.site("gripper/pinch").id)
            dq = np.linalg.lstsq(J[:, :6], np.asarray(d), rcond=None)[0]
            q = env.d.ctrl[env.arm_act].copy()
            for _ in range(30):
                env.step(np.r_[q + dq, 1.0])
            for k, m in CANDIDATES.items():
                after = view(m)
                if before[k] is not None and after is not None:
                    shifts[k][axis].append(float(np.linalg.norm(after - before[k])))
    out = {k: {a: (round(float(np.mean(v)), 2) if v else None) for a, v in per.items()} for k, per in shifts.items()}
    path = ROOT / "report" / "eval" / "wrist_mount_candidates.json"
    path.write_text(json.dumps({"seeds": SEEDS, "offset_mm": 6, "image_px": 128,
                                "fixture_vs_peg_shift_px": out, "mounts": CANDIDATES}, indent=1, default=list))
    for k, v in out.items():
        print(f"{k:36s} x {v['x']} px   y {v['y']} px")


if __name__ == "__main__":
    main()
