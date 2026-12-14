"""Export outputs/data/demos.hdf5 to a LeRobotDataset (v3.0 format) — optional.

Training in this repo reads the HDF5 file directly; this script exists so the demonstrations can be
used with the LeRobot ecosystem. LeRobot is not a project dependency, add it for this run only:

    uv run --with "lerobot[dataset]==0.7.1" python scripts/export_lerobot.py

Images are stored as image files by default (no video encoding: on Windows torchcodec cannot decode
and AV1 encoding is slow). Pass --videos to encode mp4 instead.
The simulation timestamps of the joint state and of each camera frame are kept as extra features.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = "insert the red peg into the blue hole"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "outputs" / "data" / "demos.hdf5"))
    ap.add_argument("--dst", default=str(ROOT / "outputs" / "data" / "lerobot_a0912_peg"))
    ap.add_argument("--repo-id", default="local/a0912_peg_in_hole")
    ap.add_argument("--videos", action="store_true")
    ap.add_argument("--max-episodes", type=int, default=None)
    args = ap.parse_args()

    try:
        from lerobot.datasets import LeRobotDataset
    except ImportError:
        sys.exit('LeRobot is not installed. Run: uv run --with "lerobot[dataset]==0.7.1" '
                 "python scripts/export_lerobot.py")

    dst = Path(args.dst)
    shutil.rmtree(dst, ignore_errors=True)
    img = {"dtype": "video" if args.videos else "image", "shape": (128, 128, 3),
           "names": ["height", "width", "channels"]}
    state_names = [f"joint_{i}" for i in range(1, 7)] + ["gripper"]
    one = {"dtype": "float32", "shape": (1,), "names": None}
    features = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": state_names},
        "observation.images.front": img,
        "observation.images.wrist": img,
        "action": {"dtype": "float32", "shape": (7,), "names": state_names},
        "observation.sim_time.state": one,
        "observation.sim_time.front": one,
        "observation.sim_time.wrist": one,
    }
    with h5py.File(args.src, "r") as f:
        fps = int(f.attrs["control_hz"])
        ds = LeRobotDataset.create(repo_id=args.repo_id, fps=fps, features=features, root=dst,
                                   robot_type="doosan_a0912_robotiq_2f85", use_videos=args.videos)
        eps = sorted(k for k in f.keys() if k.startswith("episode_"))[: args.max_episodes]
        for n, name in enumerate(eps):
            e = f[name]
            o = e["obs"]
            state = np.concatenate([o["qpos"][:], o["gripper"][:]], axis=1).astype(np.float32)
            act = e["action"][:].astype(np.float32)
            front, wrist = o["img_front"][:], o["img_wrist"][:]
            ts, tf, tw = o["t_state"][:], o["t_front"][:], o["t_wrist"][:]
            for t in range(len(act)):
                ds.add_frame({
                    "observation.state": state[t],
                    "observation.images.front": front[t],
                    "observation.images.wrist": wrist[t],
                    "action": act[t],
                    "observation.sim_time.state": np.array([ts[t]], np.float32),
                    "observation.sim_time.front": np.array([tf[t]], np.float32),
                    "observation.sim_time.wrist": np.array([tw[t]], np.float32),
                    "task": TASK,
                })
            ds.save_episode()
            if (n + 1) % 10 == 0:
                print(f"exported {n + 1}/{len(eps)}", flush=True)
        ds.finalize()
    back = LeRobotDataset(args.repo_id, root=dst)
    print(json.dumps({"episodes": back.num_episodes, "frames": len(back), "root": str(dst)}))


if __name__ == "__main__":   # LeRobot spawns worker processes; Windows re-imports this module
    main()
