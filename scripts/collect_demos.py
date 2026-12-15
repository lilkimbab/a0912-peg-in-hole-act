"""Collect expert demonstrations into one HDF5 file (only successful episodes are kept).

    uv run python scripts/collect_demos.py --n 100 --noise-deg 0.3

Layout of outputs/data/demos.hdf5
  attrs                    : config (JSON), control_hz, cameras, image size, noise, seeds
  episode_XXXX/            : attrs seed, length, layout (peg/hole xy + yaw), time_s
      obs/qpos      (T,6)  measured joint angles [rad]
      obs/qvel      (T,6)  joint velocities [rad/s]
      obs/gripper   (T,1)  finger opening 0 (open) .. 1 (closed)
      obs/t_state   (T,)   sim time when the joint state was read [s]
      obs/img_front (T,128,128,3) uint8,  obs/t_front (T,)  sim time of each frame [s]
      obs/img_wrist (T,128,128,3) uint8,  obs/t_wrist (T,)
      action        (T,7)  label: clean expert joint targets [rad] + gripper command 0..1
      action_exec   (T,7)  what was actually sent (label + DART noise in free-space phases)
      phase         (T,)   index into a0912sim.expert.PHASES
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import h5py  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.env import CONTROL_HZ, PegInHoleEnv  # noqa: E402
from a0912sim.expert import PHASES, ExpertParams, NoiseInjector, ScriptedExpert  # noqa: E402
from a0912sim.rollout import run_episode  # noqa: E402
from a0912sim.scene import FRONT_CAM, IMG_SIZE, WRIST_CAM  # noqa: E402
from a0912sim.task import TRAIN_SEED_START, TaskConfig  # noqa: E402
from a0912sim.video import EpisodeVideo  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="number of successful demos to keep")
    ap.add_argument("--start-seed", type=int, default=TRAIN_SEED_START)
    ap.add_argument("--noise-deg", type=float, default=0.3)
    ap.add_argument("--grasp-offset-mm", type=float, default=0.0, help="expert grasp point varied by +-this")
    ap.add_argument("--approach-offset-mm", type=float, default=0.0,
                    help="expert approach ends 5..this mm off the pre-grasp point; the descent corrects it")
    ap.add_argument("--transport-offset-mm", type=float, default=0.0,
                    help="expert transport ends 5..this mm off the hole; the align phase corrects it")
    ap.add_argument("--grasp-turn-deg", type=float, default=0.0,
                    help="rotate the grasp by this much (90: fingers close along the approach direction)")
    ap.add_argument("--regrasp", action="store_true",
                    help="close, open, turn the wrist 90 deg, close again: centres the peg in both axes")
    ap.add_argument("--wrist-mount", default="back", choices=["back", "side"], help="wrist camera mount")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "data" / "demos.hdf5"))
    ap.add_argument("--videos", type=int, default=2, help="save the first N demos as mp4")
    args = ap.parse_args()

    env = PegInHoleEnv(TaskConfig(wrist_mount=args.wrist_mount), render=True)
    params = ExpertParams(grasp_offset=args.grasp_offset_mm / 1e3, transport_offset=args.transport_offset_mm / 1e3,
                     approach_offset=args.approach_offset_mm / 1e3,
                     grasp_turn_deg=args.grasp_turn_deg,
                     regrasp=args.regrasp)
    expert = ScriptedExpert(env, params)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept, tried, failed, t0 = 0, 0, [], time.time()
    with h5py.File(out, "w") as f:
        f.attrs["config"] = json.dumps(asdict(env.cfg))
        f.attrs["expert_params"] = json.dumps(asdict(params))
        f.attrs["control_hz"] = CONTROL_HZ
        f.attrs["cameras"] = json.dumps([FRONT_CAM, WRIST_CAM])
        f.attrs["img_size"] = IMG_SIZE
        f.attrs["noise_deg"] = args.noise_deg
        f.attrs["phases"] = json.dumps(PHASES)
        seed = args.start_seed
        while kept < args.n:
            buf = {k: [] for k in ["qpos", "qvel", "gripper", "t_state", "img_front", "t_front",
                                   "img_wrist", "t_wrist", "action", "action_exec", "phase"]}
            noise = NoiseInjector(args.noise_deg, seed=seed)
            gen = None
            label = {}

            def act(obs, k):
                nonlocal gen
                if k == 0:
                    gen = expert.actions()
                a = next(gen)
                label["a"] = a
                return noise(a, expert.phase)

            def record(obs, a_exec, env_):
                for key in ["qpos", "qvel", "gripper", "t_state", f"img_{FRONT_CAM}", f"t_{FRONT_CAM}",
                            f"img_{WRIST_CAM}", f"t_{WRIST_CAM}"]:
                    buf[key].append(obs[key])
                buf["action"].append(label["a"])
                buf["action_exec"].append(a_exec)
                buf["phase"].append(PHASES.index(expert.phase))

            res = run_episode(env, seed, act, on_step=record)
            tried += 1
            if not res.success:
                failed.append((seed, res.outcome))
                seed += 1
                continue
            g = f.create_group(f"episode_{kept:04d}")
            L = env.layout
            g.attrs["expert_variation"] = json.dumps(expert.variation)
            g.attrs.update({"seed": seed, "length": len(buf["action"]), "time_s": res.time_s,
                            "peg_xy": L.peg_xy, "peg_yaw": L.peg_yaw, "hole_xy": L.hole_xy,
                            "hole_yaw": L.hole_yaw})
            o = g.create_group("obs")
            for key in ["qpos", "qvel", "gripper"]:
                o.create_dataset(key, data=np.asarray(buf[key], np.float32))
            for key in ["t_state", "t_front", "t_wrist"]:
                o.create_dataset(key, data=np.asarray(buf[key], np.float64))
            for key in ["img_front", "img_wrist"]:
                o.create_dataset(key, data=np.asarray(buf[key], np.uint8), compression="gzip",
                                 compression_opts=4, chunks=(1, IMG_SIZE, IMG_SIZE, 3))
            g.create_dataset("action", data=np.asarray(buf["action"], np.float32))
            g.create_dataset("action_exec", data=np.asarray(buf["action_exec"], np.float32))
            g.create_dataset("phase", data=np.asarray(buf["phase"], np.int8))
            if kept < args.videos:
                replay_video(env, expert, seed, args.noise_deg,
                             ROOT / "outputs" / "videos" / f"{out.stem}_{kept:02d}_seed{seed}.mp4")
            kept += 1
            seed += 1
            if kept % 10 == 0:
                print(f"kept {kept}/{args.n}  tried {tried}  ({time.time() - t0:.0f} s)", flush=True)
        f.attrs["seeds_tried"] = json.dumps([args.start_seed, seed - 1])
        f.attrs["failed_seeds"] = json.dumps(failed)
    size = out.stat().st_size / 2**20
    print(json.dumps({"kept": kept, "tried": tried, "expert_success_rate": kept / tried,
                      "failed": failed, "file_MB": round(size, 1), "wall_s": round(time.time() - t0)}))


def replay_video(env, expert, seed, noise_deg, path):
    """Re-run the same seed (deterministic) and save a side-by-side video of it."""
    vid = EpisodeVideo(env, path)
    noise = NoiseInjector(noise_deg, seed=seed)
    state = {}

    def act(obs, k):
        if k == 0:
            state["gen"] = expert.actions()
        a = noise(next(state["gen"]), expert.phase)
        ts = env.task_state()
        vid.add(f"expert demo  seed {seed}  t={env.time:4.2f}s  phase={expert.phase:9s}  "
                f"depth={ts.depth * 1e3:5.1f}mm  axis_err={ts.axis_err * 1e3:4.1f}mm", obs)
        return a

    run_episode(env, seed, act)
    vid.save()
    vid.close()


if __name__ == "__main__":
    main()
