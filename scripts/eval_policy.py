"""Evaluate a trained ACT policy on fixed, unseen initial layouts.

    uv run python scripts/eval_policy.py --ckpt outputs/checkpoints/act_main/final.pt --tag main
    # robustness: camera latency 50 ms, whole-chunk execution
    uv run python scripts/eval_policy.py --ckpt ... --latency-ms 50 --tag lat50
    uv run python scripts/eval_policy.py --ckpt ... --n-exec 40 --tag fullchunk

Default seeds 10000-10049 (never used for demonstrations). Writes outputs/eval/<tag>.json,
<tag>_traj.npz (per-step state, rollout.STEP_COLUMNS) and videos of the first few successes and failures.
"""
import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.env import CONTROL_HZ, PegInHoleEnv  # noqa: E402
from a0912sim.policy import ACTPolicy  # noqa: E402
from a0912sim.rollout import EpisodeResult, StepLog, run_episode, wilson_ci  # noqa: E402
from a0912sim.task import EVAL_EPISODES, EVAL_SEED_START, TaskConfig  # noqa: E402
from a0912sim.video import EpisodeVideo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--start-seed", type=int, default=EVAL_SEED_START)
    ap.add_argument("--n", type=int, default=EVAL_EPISODES)
    ap.add_argument("--n-exec", type=int, default=10, help="actions executed per predicted chunk")
    ap.add_argument("--te", action="store_true", help="temporal ensembling (predict every step)")
    ap.add_argument("--shift-mm", type=float, nargs=2, default=None, metavar=("DX", "DY"),
                    help="DIAGNOSTIC: shift every commanded TCP position by (DX, DY) mm in world x/y (Jacobian step on "
                         "the joint targets), to test whether a constant placement bias explains the failures")
    ap.add_argument("--replan-on-stop", action="store_true",
                    help="cut each chunk where its commanded motion comes to a stop and predict again there")
    ap.add_argument("--latency-ms", type=float, default=0.0, help="camera latency (multiple of 50 ms)")
    ap.add_argument("--videos", type=int, default=2, help="save up to N success and N failure videos")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="policy inference device: cpu | cuda | xpu | auto")
    args = ap.parse_args()

    lat_steps = int(round(args.latency_ms / 1000 * CONTROL_HZ))
    pol = ACTPolicy(args.ckpt, n_exec=args.n_exec, temporal_ensemble=args.te, latency_steps=lat_steps,
                    threads=args.threads, device=args.device, replan_on_stop=args.replan_on_stop)
    env = PegInHoleEnv(TaskConfig(wrist_mount=pol.wrist_mount), render=True)
    act_fn = pol if args.shift_mm is None else ShiftedPolicy(pol, env, np.array(args.shift_mm) / 1e3)
    out_dir = ROOT / "outputs" / "eval"
    vid_dir = ROOT / "outputs" / "videos" / "eval" / args.tag
    results, saved, t0 = [], Counter(), time.time()
    traj = {}
    # Each finished episode is kept in <tag>_partial/ so an interrupted run continues where it stopped.
    part = out_dir / f"{args.tag}_partial"
    part.mkdir(parents=True, exist_ok=True)
    run_args = {k: v for k, v in vars(args).items() if k not in ("threads",)}
    if (part / "args.json").exists() and json.loads((part / "args.json").read_text()) != run_args:
        raise SystemExit(f"{part} holds episodes from different settings; use another --tag or delete it")
    (part / "args.json").write_text(json.dumps(run_args))
    for seed in range(args.start_seed, args.start_seed + args.n):
        kind_of = lambda r: "success" if r.success else "failure"  # noqa: E731
        if (part / f"seed{seed}.json").exists():
            r = EpisodeResult(**json.loads((part / f"seed{seed}.json").read_text()))
            with np.load(part / f"seed{seed}.npz") as z:     # closed again, so the folder can be removed at the end
                traj.update({k: z[k] for k in z.files})
            saved[kind_of(r)] += bool(r.info.get("video"))
            results.append(r)
            continue
        pol.reset()
        log = StepLog()
        r = run_episode(env, seed, act_fn, on_step=log)
        arrays = log.arrays(seed, env)
        traj.update(arrays)
        r.info = {"image_age_ms_mean": 1e3 * float(np.mean(pol.used_image_age)),
                  "device": args.device, "infer_ms_mean": 1e3 * float(np.mean(pol.infer_times)), "n_infer": len(pol.infer_times)}
        results.append(r)
        print(f"seed {seed}: {r.outcome:10s} t={r.time_s:5.2f}s depth={r.final_depth_mm:6.1f}mm "
              f"axis={r.final_axis_err_mm:6.1f}mm", flush=True)
        kind = kind_of(r)
        if saved[kind] < args.videos:            # replay the same seed with recording (deterministic)
            saved[kind] += 1
            path = vid_dir / f"{kind}_{r.outcome}_seed{seed}.mp4"
            r2 = record(env, pol, seed, path, args.tag)
            r.info["video"] = path.relative_to(ROOT).as_posix()
            r.info["video_replay_outcome"] = r2.outcome   # replay should reproduce the evaluated episode
            if r2.outcome != r.outcome:
                print(f"  note: video replay of seed {seed} ended as {r2.outcome}", flush=True)
        np.savez_compressed(part / f"seed{seed}.npz", **arrays)
        (part / f"seed{seed}.json").write_text(json.dumps(asdict(r)))
    k = sum(r.success for r in results)
    lo, hi = wilson_ci(k, len(results))
    ckpt = Path(args.ckpt).resolve()
    ckpt_s = ckpt.relative_to(ROOT).as_posix() if ckpt.is_relative_to(ROOT) else ckpt.name
    summary = {"tag": args.tag, "ckpt": ckpt_s,
               "seeds": [args.start_seed, args.start_seed + args.n - 1], "n": len(results),
               "success": k, "rate": k / len(results), "ci95": [lo, hi],
               "outcomes": dict(Counter(r.outcome for r in results)),
               "n_exec": None if args.te else args.n_exec, "temporal_ensemble": args.te,
               "replan_on_stop": args.replan_on_stop, "shift_mm": args.shift_mm,
               "predictions_per_episode": float(np.mean([r.info["n_infer"] for r in results])),
               "latency_ms": args.latency_ms, "latency_steps": lat_steps,
               "measured_image_age_ms": float(np.mean([r.info["image_age_ms_mean"] for r in results])),
               "mean_success_time_s": float(np.mean([r.time_s for r in results if r.success])) if k else None,
               "wrist_mount": pol.wrist_mount, "device": args.device,
               "infer_ms_mean": float(np.mean([r.info["infer_ms_mean"] for r in results])),
               "wall_min_last_run": round((time.time() - t0) / 60, 1)}
    print(json.dumps(summary, indent=1))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}.json").write_text(json.dumps({"summary": summary,
                                                          "episodes": [asdict(r) for r in results]}, indent=1))
    np.savez_compressed(out_dir / f"{args.tag}_traj.npz", **traj)
    shutil.rmtree(part)


class ShiftedPolicy:
    """Diagnostic wrapper: moves each commanded joint target so that its TCP moves by a fixed world (dx, dy)."""

    def __init__(self, pol, env, shift_xy):
        import mujoco
        self.pol, self.env, self.mj = pol, env, mujoco
        self.d = mujoco.MjData(env.m)
        self.site = env.m.site("gripper/pinch").id
        self.shift = np.array([shift_xy[0], shift_xy[1], 0.0])
        from a0912sim import robot as R
        self.dofs = np.array([env.m.jnt_dofadr[env.m.joint(j).id] for j in R.ARM_JOINTS])

    def __getattr__(self, name):          # used_image_age, infer_times, frames, reset ... of the wrapped policy
        return getattr(self.pol, name)

    def __call__(self, obs, k=None):
        a = self.pol(obs, k)
        self.d.qpos[:] = self.env.d.qpos
        self.d.qpos[self.env.qadr] = a[:6]
        self.mj.mj_kinematics(self.env.m, self.d)
        self.mj.mj_comPos(self.env.m, self.d)
        J = np.zeros((3, self.env.m.nv))
        self.mj.mj_jacSite(self.env.m, self.d, J, None, self.site)
        a = a.copy()
        a[:6] += np.linalg.lstsq(J[:, self.dofs], self.shift, rcond=None)[0]
        return a


def record(env, pol, seed, path, tag):
    vid = EpisodeVideo(env, path)
    pol.reset()

    def act(obs, k):
        a = pol(obs, k)
        ts = env.task_state()
        shown = pol.frames[0] if pol.frames else obs       # the (possibly delayed) images used
        vid.add(f"ACT [{tag}]  seed {seed}  t={env.time:4.2f}s  depth={ts.depth * 1e3:5.1f}mm  "
                f"axis_err={ts.axis_err * 1e3:4.1f}mm  success={ts.success}", shown)
        return a

    r = run_episode(env, seed, act)
    vid.save()
    vid.close()
    return r


if __name__ == "__main__":
    main()
