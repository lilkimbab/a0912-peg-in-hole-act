"""Success rate by how far the peg is off the hole axis when it first reaches the hole, pooled over runs.

    uv run python scripts/misalignment_bins.py --tags main main_v2 main_v3 v2_exec40 final_test
Reads outputs/eval/<tag>_analysis.csv (from analyze_eval.py) -> report/eval/misalignment_bins.json
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EDGES = [0, 2, 4, 6, 8, 10, 1000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    off, ok = [], []
    for t in args.tags:
        for r in csv.DictReader(open(ROOT / "outputs" / "eval" / f"{t}_analysis.csv", encoding="utf-8")):
            if r.get("dx_mm"):                         # episodes that reached the hole
                off.append(max(abs(float(r["dx_mm"])), abs(float(r["dy_mm"]))))
                ok.append(r["outcome"] == "success")
    off, ok = np.array(off), np.array(ok)
    bins = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (off >= lo) & (off < hi)
        bins.append({"offset_mm": [lo, hi], "n": int(m.sum()),
                     "success_rate": round(float(ok[m].mean()), 3) if m.any() else None})
    out = {"tags": args.tags, "attempts": int(len(off)), "bins": bins,
           "offset": "max(|dx|, |dy|) of the peg axis in the hole frame at the first attempt"}
    (ROOT / "report" / "eval" / "misalignment_bins.json").write_text(json.dumps(out, indent=1))
    for b in bins:
        print(b)


if __name__ == "__main__":
    main()
