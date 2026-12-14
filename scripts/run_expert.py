"""Run the scripted expert on random layouts and report its success rate (no rendering).

    uv run python scripts/run_expert.py --n 100 --start-seed 0
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.env import PegInHoleEnv  # noqa: E402
from a0912sim.expert import NoiseInjector, ScriptedExpert  # noqa: E402
from a0912sim.rollout import run_episode, wilson_ci  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start-seed", type=int, default=0)
    ap.add_argument("--noise-deg", type=float, default=0.0, help="DART noise on executed joint targets")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "expert_eval.json"))
    args = ap.parse_args()

    env = PegInHoleEnv(render=False)
    expert = ScriptedExpert(env)
    results, t0 = [], time.time()
    for seed in range(args.start_seed, args.start_seed + args.n):
        gen = None
        noise = NoiseInjector(args.noise_deg, seed=seed)

        def act(obs, k):
            nonlocal gen
            if k == 0:
                gen = expert.actions()
            return noise(next(gen), expert.phase)

        expert.ik_fail = 0
        r = run_episode(env, seed, act)
        r.info = {"phase_at_end": expert.phase, "ik_fail_steps": expert.ik_fail}
        results.append(r)
        if not r.success:
            print(f"seed {seed}: {r.outcome} (phase {expert.phase}, depth {r.final_depth_mm:.1f} mm, "
                  f"axis {r.final_axis_err_mm:.1f} mm, tilt {r.final_tilt_deg:.1f})")
    k = sum(r.success for r in results)
    lo, hi = wilson_ci(k, len(results))
    summary = {"noise_deg": args.noise_deg, "n": len(results), "success": k, "rate": k / len(results), "ci95": [lo, hi],
               "outcomes": Counter(r.outcome for r in results),
               "mean_time_s": sum(r.time_s for r in results if r.success) / max(k, 1),
               "wall_s": time.time() - t0}
    print(json.dumps(summary, indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "episodes": [asdict(r) for r in results]},
                                         indent=1))


if __name__ == "__main__":
    main()
