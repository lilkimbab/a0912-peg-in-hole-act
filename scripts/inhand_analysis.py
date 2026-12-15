"""Split the peg's misalignment at the hole into (a) where the policy put the TCP and (b) where the peg sits
in the hand, and measure how much the policy compensates the in-hand offset.

    uv run python scripts/inhand_analysis.py --tags main main_v2 v2_exec40 final_test
-> report/eval/inhand_decomposition.json

For every episode that reached the hole (first step with the peg bottom within 3 mm of the hole top and the axis
within 20 mm), in world x / y (mm):
  tcp_hole = TCP - hole axis, inhand = peg centre - TCP, peg_hole = tcp_hole + inhand.
  grasp    = peg centre - TCP when the gripper starts to close.
compensation slope = least-squares slope of tcp_hole on inhand (-1: the policy fully moves the TCP to cancel the
in-hand offset, 0: it ignores it).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_eval import C  # noqa: E402
from a0912sim.task import TaskConfig  # noqa: E402


def stats(v):
    return {"mean": round(float(v.mean()), 2), "std": round(float(v.std()), 2),
            "median_abs": round(float(np.median(np.abs(v))), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    args = ap.parse_args()
    cfg = TaskConfig()
    out = {}
    for tag in args.tags:
        js = json.loads((ROOT / "outputs" / "eval" / f"{tag}.json").read_text())
        rows = []
        with np.load(ROOT / "outputs" / "eval" / f"{tag}_traj.npz") as z:
            for ep in js["episodes"]:
                S, L = z[f"seed{ep['seed']}_steps"], z[f"seed{ep['seed']}_layout"]
                near = np.flatnonzero((S[:, C["depth"]] > -0.003) & (S[:, C["axis_err"]] < 0.02)
                                      & (S[:, C["peg_z"]] > cfg.peg_height / 2 + 0.01))
                kc = np.flatnonzero(S[:, C["a_grip"]] > 0.5)
                if not len(near) or not len(kc):
                    continue
                k = near[0]
                tcp = S[k, C["tcp_x"]:C["tcp_y"] + 1]
                peg = S[k, C["peg_x"]:C["peg_y"] + 1]
                grasp = S[kc[0], C["peg_x"]:C["peg_y"] + 1] - S[kc[0], C["tcp_x"]:C["tcp_y"] + 1]
                rows.append([*((tcp - L[3:5]) * 1e3), *((peg - tcp) * 1e3), *((peg - L[3:5]) * 1e3), *(grasp * 1e3)])
        R = np.array(rows)
        res = {"episodes": len(R)}
        for ai, ax in enumerate("xy"):
            res[ax] = {"tcp_hole": stats(R[:, ai]), "inhand": stats(R[:, 2 + ai]), "peg_hole": stats(R[:, 4 + ai]),
                       "grasp": stats(R[:, 6 + ai]),
                       "compensation_slope": round(float(np.polyfit(R[:, 2 + ai], R[:, ai], 1)[0]), 2),
                       "corr_peg_hole_vs_inhand": round(float(np.corrcoef(R[:, 4 + ai], R[:, 2 + ai])[0, 1]), 2)}
        out[tag] = res
        print(f"{tag:12s} y: tcp-hole std {res['y']['tcp_hole']['std']:.1f} | in-hand mean {res['y']['inhand']['mean']:+.1f} "
              f"std {res['y']['inhand']['std']:.1f} | peg-hole mean {res['y']['peg_hole']['mean']:+.1f} std "
              f"{res['y']['peg_hole']['std']:.1f} | slope {res['y']['compensation_slope']:+.2f}")
    (ROOT / "report" / "eval" / "inhand_decomposition.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
