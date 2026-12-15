"""Training curves (L1 of the normalised action chunk vs step) of the trained models.

    uv run python scripts/plot_training.py --runs act_main act_v2 act_v3 act_v4
-> report/figures/training_loss.png, and a copy of each run's train_log.csv / summary.json in report/training/
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"act_main": "model 1 (100 demos)", "act_v2": "model 2 (corrective demos)",
          "act_v3": "model 3 (+ keypoints)", "act_v4": "model 4 (side wrist camera)",
          "act_v5": "model 5 (regrasp, final)"}
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    out_dir = ROOT / "report" / "training"
    out_dir.mkdir(parents=True, exist_ok=True)
    assert len(args.runs) <= len(COLORS), "add colours for more runs"
    for run, col in zip(args.runs, COLORS):
        d = ROOT / "outputs" / "checkpoints" / run
        rows = list(csv.DictReader(open(d / "train_log.csv", newline="")))
        steps = [int(r["step"]) for r in rows]
        l1 = [float(r["l1"]) for r in rows]
        ax.plot(steps, l1, color=col, lw=2, label=LABELS.get(run, run))
        shutil.copy(d / "train_log.csv", out_dir / f"{run}_train_log.csv")
        if (d / "summary.json").exists():
            shutil.copy(d / "summary.json", out_dir / f"{run}_summary.json")
    ax.set_yscale("log")
    ax.set_xlabel("training step (batch 64)")
    ax.set_ylabel("L1 of normalised action chunk")
    ax.grid(color="#eeeeee", lw=0.8, which="both")
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Training loss (each run resumed after GPU memory errors; logs show the kept steps)",
                 fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "report" / "figures" / "training_loss.png")
    print(json.dumps({r: LABELS.get(r, r) for r in args.runs}))


if __name__ == "__main__":
    main()
