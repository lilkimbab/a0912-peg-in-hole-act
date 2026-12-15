"""Paired comparison of evaluation runs on the same seeds (robustness test).

    uv run python scripts/robustness_table.py --base main --variants lat50 lat100 exec20 exec40

Every run uses seeds 10000-10049, so each seed gives a pair (base outcome, variant outcome).
For each variant: success rate with Wilson 95 % interval, the 2x2 pair counts, and the exact two-sided
McNemar p-value (binomial test on the discordant pairs). Writes report/eval/<name>.{json,md}.
"""
import argparse
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.rollout import wilson_ci  # noqa: E402


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def describe(s):
    if s["temporal_ensemble"]:
        ex = "temporal ensemble (predict every step)"
    elif s.get("replan_on_stop"):
        ex = f"execute up to {s['n_exec']} steps, replan where the motion stops"
    else:
        ex = f"execute {s['n_exec']} of 40 steps, then replan"
    return f"camera latency {s['latency_ms']:.0f} ms, {ex}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="main")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--name", default="robustness", help="output file name in report/eval/")
    args = ap.parse_args()
    ev = ROOT / "outputs" / "eval"
    runs = {t: json.loads((ev / f"{t}.json").read_text(encoding="utf-8")) for t in [args.base, *args.variants]}
    base_ok = {e["seed"]: e["success"] for e in runs[args.base]["episodes"]}
    rows = []
    for t, r in runs.items():
        s = r["summary"]
        ok = {e["seed"]: e["success"] for e in r["episodes"]}
        assert set(ok) == set(base_ok), f"{t}: seeds differ from {args.base}"
        k, n = sum(ok.values()), len(ok)
        lo, hi = wilson_ci(k, n)
        both = sum(base_ok[i] and ok[i] for i in ok)
        only_base = sum(base_ok[i] and not ok[i] for i in ok)
        only_var = sum(ok[i] and not base_ok[i] for i in ok)
        rows.append({"tag": t, "ckpt": s["ckpt"], "setting": describe(s), "success": k, "n": n, "rate": k / n, "ci95": [lo, hi],
                     "outcomes": s["outcomes"], "measured_image_age_ms": s["measured_image_age_ms"],
                     "mean_success_time_s": s["mean_success_time_s"],
                     "paired_vs_base": None if t == args.base else
                     {"both_success": both, "base_only": only_base, "variant_only": only_var,
                      "both_fail": n - both - only_base - only_var,
                      "mcnemar_p": mcnemar_exact(only_base, only_var)}})
    out = ROOT / "report" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps({"base": args.base, "runs": rows}, indent=1), encoding="utf-8")
    fails = ["grasp_fail", "dropped", "misaligned", "jammed", "timeout"]
    lines = ["| 설정 | 성공 | 95% 구간 | 기준만 성공 / 변형만 성공 | McNemar p | 실패 유형 | 실제 영상 나이 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        p = r["paired_vs_base"]
        pair = "(기준)" if p is None else f"{p['base_only']} / {p['variant_only']}"
        pv = "" if p is None else f"{p['mcnemar_p']:.3f}"
        fl = ", ".join(f"{f} {r['outcomes'][f]}" for f in fails if r["outcomes"].get(f)) or "-"
        lines.append(f"| {r['tag']}: {r['setting']} | {r['success']}/{r['n']} ({100 * r['rate']:.0f}%) | "
                     f"{100 * r['ci95'][0]:.0f}~{100 * r['ci95'][1]:.0f}% | {pair} | {pv} | {fl} | "
                     f"{r['measured_image_age_ms']:.0f} ms |")
    (out / f"{args.name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
