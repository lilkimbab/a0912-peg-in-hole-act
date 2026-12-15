"""Figure + numbers for the failure analysis: how visible a 6 mm misalignment of the held peg is in the two
128 px cameras, for an offset along world x (the fingers' closing direction) and along world y.

Starts from the expert's pose just before insertion (peg bottom 8 mm above the hole), shifts the TCP by a
Jacobian step, and measures how far the blue fixture moves relative to the red peg in each image
(centroid of colour masks).

    uv run python scripts/figure_wrist_view.py      # -> report/figures/wrist_view_offset.png, report/eval/view_offset.json
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.env import PegInHoleEnv  # noqa: E402
from a0912sim.expert import ScriptedExpert  # noqa: E402

CAMS = ["wrist", "front"]


def centroids(img):
    i = img.astype(int)
    r, g, b = i[..., 0], i[..., 1], i[..., 2]
    blue, red = (b > r + 60) & (b > g + 20), (r > g + 60) & (r > b + 60)
    c = lambda m: np.array([np.nonzero(m)[1].mean(), np.nonzero(m)[0].mean()])  # noqa: E731
    return c(blue) - c(red)                       # fixture centre relative to peg centre (px)


def aligned_pose(env, seed):
    expert = ScriptedExpert(env)
    env.reset(seed=seed)
    gen = expert.actions()
    while expert.phase != "insert":
        env.step(next(gen))


def shift(env, d_world):
    J = np.zeros((3, env.m.nv))
    mujoco.mj_jacSite(env.m, env.d, J, None, env.m.site("gripper/pinch").id)
    dq = np.linalg.lstsq(J[:, :6], np.asarray(d_world), rcond=None)[0]
    q = env.d.ctrl[env.arm_act].copy()
    for _ in range(30):
        env.step(np.r_[q + dq, 1.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="10002,10005,10008")
    ap.add_argument("--offset-mm", type=float, default=6.0)
    args = ap.parse_args()
    env = PegInHoleEnv(render=True)
    off = args.offset_mm / 1e3
    cases = {"aligned": None, f"{args.offset_mm:.0f} mm along x": [off, 0, 0],
             f"{args.offset_mm:.0f} mm along y": [0, off, 0]}
    shots, moves = {}, {k: {c: [] for c in CAMS} for k in cases if cases[k] is not None}
    for si, seed in enumerate(int(s) for s in args.seeds.split(",")):
        for name, d in cases.items():
            aligned_pose(env, seed)
            ref = {c: centroids(env.render(c)) for c in CAMS}
            if d is not None:
                shift(env, d)
                for c in CAMS:
                    moves[name][c].append(float(np.linalg.norm(centroids(env.render(c)) - ref[c])))
            if si == 0:
                shots[name] = env.render("wrist")
    summary = {name: {c: round(float(np.mean(v)), 2) for c, v in per.items()} for name, per in moves.items()}
    out_json = ROOT / "report" / "eval" / "view_offset.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"seeds": args.seeds, "offset_mm": args.offset_mm, "image_px": 128,
                                    "fixture_vs_peg_shift_px_mean": summary}, indent=1))
    print(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.3), dpi=150)
    for a, (name, img) in zip(axes, shots.items()):
        a.imshow(img, interpolation="nearest")
        sub = "" if name == "aligned" else \
            f"\nshift: wrist {summary[name]['wrist']:.1f} px, front {summary[name]['front']:.1f} px"
        a.set_title(name + sub, fontsize=8.5)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle("Wrist camera (128 px, policy input) just before insertion", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = ROOT / "report" / "figures" / "wrist_view_offset.png"
    fig.savefig(out)
    print("->", out)


if __name__ == "__main__":
    main()
