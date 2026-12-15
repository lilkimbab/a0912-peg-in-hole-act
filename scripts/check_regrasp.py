"""How much in-hand offset is left when the expert grasps with a deliberate position error, for three grasp
strategies (the policy's approach errors behave like this error).

    uv run python scripts/check_regrasp.py --n 30      # -> report/eval/regrasp_check.json

  normal   : one grasp, fingers close along world x (models 1-4)
  turned   : one grasp turned 90 deg, fingers close along world y
  regrasp  : grasp, lift 15 mm (the peg centres between the pads), set down, open, turn 90 deg, grasp again
The grasp point is shifted by up to +-10 mm in x and y (uniform, no correction during the descent).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.env import PegInHoleEnv  # noqa: E402
from a0912sim.expert import ExpertParams, NoiseInjector, ScriptedExpert  # noqa: E402
from a0912sim.rollout import run_episode  # noqa: E402

STRATEGIES = {"normal": {}, "turned": {"grasp_turn_deg": 90.0}, "regrasp": {"regrasp": True}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--error-mm", type=float, default=10.0)
    args = ap.parse_args()
    env = PegInHoleEnv(render=False)
    out = {}
    for name, kw in STRATEGIES.items():
        expert = ScriptedExpert(env, ExpertParams(grasp_offset=args.error_mm / 1e3, **kw))
        inhand, ok = [], 0
        for seed in range(args.n):
            noise = NoiseInjector(0.3, seed=seed)
            state = {"lifted": None}

            def act(obs, k):
                if k == 0:
                    state["gen"] = expert.actions()
                return noise(next(state["gen"]), expert.phase)

            def on_step(obs, action, env_):
                if state["lifted"] is None and env_.task_state().peg_pos[2] > env_.cfg.peg_height / 2 + 0.03:
                    tcp, _ = env_.tcp_pose()
                    state["lifted"] = (env_.task_state().peg_pos[:2] - tcp[:2]) * 1e3

            r = run_episode(env, seed, act, on_step=on_step)
            ok += r.success
            if state["lifted"] is not None:
                inhand.append(state["lifted"])
        a = np.abs(np.array(inhand))
        m = a.max(axis=1)
        out[name] = {"expert_success": f"{ok}/{args.n}", "inhand_abs_x_median": round(float(np.median(a[:, 0])), 2),
                     "inhand_abs_y_median": round(float(np.median(a[:, 1])), 2),
                     "inhand_max_xy": {"median": round(float(np.median(m)), 2), "p90": round(float(np.percentile(m, 90)), 2),
                                       "max": round(float(m.max()), 2)}}
        print(name, out[name])
    (ROOT / "report" / "eval" / "regrasp_check.json").write_text(
        json.dumps({"grasp_error_mm": args.error_mm, "seeds": [0, args.n - 1], "results": out}, indent=1))


if __name__ == "__main__":
    main()
