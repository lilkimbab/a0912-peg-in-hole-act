"""Figure for the failure analysis: in-hand offset and placement error along y (the fingers' sliding axis) at the
moment the peg first reaches the hole, for the expert and the policy of models 2 and 5 (validation seeds).

    uv run python scripts/figure_bias.py      # -> report/figures/placement_bias.png
Needs outputs/eval/{expert_v2_val, val_v2_exec40, expert_v5_val, val_v5_exec40}.json and *_traj.npz.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_eval import C  # noqa: E402
from a0912sim.task import TaskConfig  # noqa: E402

RUNS = [("expert_v2_val", "expert\n(model 2 demos)", "#9c9c9c"), ("val_v2_exec40", "model 2\npolicy", "#257de0"),
        ("expert_v5_val", "expert\n(model 5 demos)", "#9c9c9c"), ("val_v5_exec40", "model 5\npolicy", "#f47230")]


def values(tag, cfg):
    js = json.loads((ROOT / "outputs" / "eval" / f"{tag}.json").read_text())
    inhand, peg = [], []
    with np.load(ROOT / "outputs" / "eval" / f"{tag}_traj.npz") as z:
        for ep in js["episodes"]:
            S, L = z[f"seed{ep['seed']}_steps"], z[f"seed{ep['seed']}_layout"]
            near = np.flatnonzero((S[:, C["depth"]] > -0.003) & (S[:, C["axis_err"]] < 0.02)
                                  & (S[:, C["peg_z"]] > cfg.peg_height / 2 + 0.01))
            if not len(near):
                continue
            k = near[0]
            inhand.append((S[k, C["peg_y"]] - S[k, C["tcp_y"]]) * 1e3)
            peg.append((S[k, C["peg_y"]] - L[4]) * 1e3)
    return np.array(inhand), np.array(peg)


def main():
    cfg = TaskConfig()
    data = {tag: values(tag, cfg) for tag, _, _ in RUNS}
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), dpi=150, sharey=True)
    titles = ["(a) peg offset in the hand, y (mm)", "(b) peg axis - hole axis, y, when the peg reaches the hole (mm)"]
    for pi, ax in enumerate(axes):
        if pi == 1:
            ax.axhspan(-4, 4, color="#eeeeee", lw=0, zorder=0)
            ax.text(-0.45, -3.7, "+-4 mm", fontsize=7, color="#666666", ha="left", va="bottom")
        for xi, (tag, label, col) in enumerate(RUNS):
            v = data[tag][pi]
            x = xi + rng.uniform(-0.18, 0.18, len(v))
            ax.scatter(x, v, s=12, color=col, alpha=0.75, edgecolors="none", zorder=2)
            ax.plot([xi - 0.3, xi + 0.3], [v.mean(), v.mean()], color="#191919", lw=2, zorder=3)
            ax.text(xi + 0.33, v.mean(), f"{v.mean():+.1f}", fontsize=7.5, va="center", color="#191919")
        ax.axhline(0, color="#666666", lw=0.8, zorder=1)
        ax.set_xticks(range(len(RUNS)))
        ax.set_xticklabels([r[1] for r in RUNS], fontsize=7.5)
        ax.set_title(titles[pi], fontsize=8.5, loc="left")
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("mm (black line: mean)")
    axes[0].set_ylim(-14, 16)
    fig.suptitle("Validation seeds 20000-20049, 40-step chunks. Regrasp removes the in-hand offset (a), "
                 "but the policy still aims ~4.5 mm off along y (b).", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = ROOT / "report" / "figures" / "placement_bias.png"
    fig.savefig(out)
    print({tag: {"inhand_mean": round(float(d[0].mean()), 2), "peg_hole_mean": round(float(d[1].mean()), 2)}
           for tag, d in data.items()}, "->", out)


if __name__ == "__main__":
    main()
