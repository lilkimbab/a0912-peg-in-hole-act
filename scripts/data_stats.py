"""Summarise the demonstration file and plot train vs evaluation layouts.

    uv run python scripts/data_stats.py
    uv run python scripts/data_stats.py --src outputs/data/demos_v2.hdf5 --tag v2
-> report/data_stats[_<tag>].json, report/figures/layout_coverage[_<tag>].png
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.task import EVAL_EPISODES, EVAL_SEED_START, TaskConfig, sample_layout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "outputs" / "data" / "demos.hdf5"))
    ap.add_argument("--tag", default="", help="suffix for the output files")
    args = ap.parse_args()
    src = Path(args.src)
    sfx = f"_{args.tag}" if args.tag else ""
    cfg = TaskConfig()
    with h5py.File(src, "r") as f:
        eps = [f[k] for k in sorted(f.keys()) if k.startswith("episode_")]
        lengths = np.array([e.attrs["length"] for e in eps])
        seeds = [int(e.attrs["seed"]) for e in eps]
        peg = np.array([e.attrs["peg_xy"] for e in eps])
        hole = np.array([e.attrs["hole_xy"] for e in eps])
        peg_yaw = np.degrees([e.attrs["peg_yaw"] for e in eps])
        hole_yaw = np.degrees([e.attrs["hole_yaw"] for e in eps])
        ts_gap = max(float(np.abs(np.diff(e["obs/t_state"][:]) - 1 / f.attrs["control_hz"]).max())
                     for e in eps)
        noise = float(f.attrs["noise_deg"])
        failed = json.loads(f.attrs["failed_seeds"])
        size_mb = src.stat().st_size / 2**20
        params = json.loads(f.attrs["expert_params"])
        var = [json.loads(e.attrs["expert_variation"]) for e in eps if "expert_variation" in e.attrs]
    ev = [sample_layout(cfg, s) for s in range(EVAL_SEED_START, EVAL_SEED_START + EVAL_EPISODES)]
    epeg = np.array([L.peg_xy for L in ev])
    ehole = np.array([L.hole_xy for L in ev])
    # nearest training layout for each eval layout (peg and hole positions jointly)
    tr = np.hstack([peg, hole])
    te = np.hstack([epeg, ehole])
    nn = np.sqrt(((te[:, None, :] - tr[None, :, :]) ** 2).sum(-1)).min(1)

    stats = {
        "episodes": len(eps), "seeds": [min(seeds), max(seeds)], "expert_failed_seeds": failed,
        "frames": int(lengths.sum()), "length_steps": {"mean": float(lengths.mean()), "min": int(lengths.min()),
                                                       "max": int(lengths.max())},
        "episode_time_s_mean": float(lengths.mean() / 20), "noise_deg": noise, "file_MB": round(size_mb, 1),
        "max_control_period_jitter_s": ts_gap,
        "eval_seeds": [EVAL_SEED_START, EVAL_SEED_START + EVAL_EPISODES - 1],
        "eval_to_nearest_train_layout_mm": {"mean": float(nn.mean() * 1e3), "min": float(nn.min() * 1e3)},
        "peg_yaw_deg_range": [float(peg_yaw.min()), float(peg_yaw.max())],
        "hole_yaw_deg_range": [float(hole_yaw.min()), float(hole_yaw.max())],
        "expert_params": params,
    }
    if var:   # expert variation actually drawn per episode (mm)
        for k in var[0]:
            mag = np.array([np.hypot(*v[k]) for v in var])
            stats[f"{k}_norm"] = {"mean": round(float(mag.mean()), 2), "max": round(float(mag.max()), 2)}
    (ROOT / "report" / f"data_stats{sfx}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))

    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    r = cfg.xy_range
    for c, lab in [(cfg.peg_xy, "peg range"), (cfg.hole_xy, "hole range")]:
        ax.add_patch(plt.Rectangle((c[1] - r, c[0] - r), 2 * r, 2 * r, fill=False, ls="--", lw=0.8))
    ax.scatter(peg[:, 1], peg[:, 0], s=10, c="tab:red", label=f"peg, train ({len(eps)})")
    ax.scatter(hole[:, 1], hole[:, 0], s=10, c="tab:blue", label=f"hole, train ({len(eps)})")
    ax.scatter(epeg[:, 1], epeg[:, 0], s=28, marker="x", c="darkred", label=f"peg, eval ({len(ev)})")
    ax.scatter(ehole[:, 1], ehole[:, 0], s=28, marker="x", c="navy", label=f"hole, eval ({len(ev)})")
    ax.scatter([0], [0], marker="s", c="k", s=40, label="robot base")
    ax.set_xlabel("y [m] (robot left +)")
    ax.set_ylabel("x [m] (forward)")
    ax.invert_xaxis()
    ax.set_aspect("equal")
    ax.set_ylim(-0.05, 0.7)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Initial layouts: training demos vs evaluation (disjoint seeds)")
    fig.tight_layout()
    fig.savefig(ROOT / "report" / "figures" / f"layout_coverage{sfx}.png", dpi=130)


if __name__ == "__main__":
    main()
