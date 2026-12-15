"""Copy the raw camera images of every demo frame into one uncompressed array, in the same frame order as
extract_features.py, for training the keypoint CNN (ACT --kp) without decoding gzip HDF5 every step.

    uv run python scripts/cache_images.py --src outputs/data/demos_v2.hdf5 --out outputs/features/v2_img

Output: <out>/imgs.npy  uint8 (frames, cameras=2, 128, 128, 3), <out>/meta.json (episode offsets)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAMS = ["img_front", "img_wrist"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "outputs" / "data" / "demos.hdf5"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with h5py.File(args.src, "r") as f:
        names = sorted(k for k in f.keys() if k.startswith("episode_"))       # same order as extract_features
        lengths = [int(f[n].attrs["length"]) for n in names]
        N = sum(lengths)
        size = f[names[0]]["obs"][CAMS[0]].shape[1:]
        imgs = np.lib.format.open_memmap(out / "imgs.npy", mode="w+", dtype=np.uint8, shape=(N, len(CAMS), *size))
        episodes, start = [], 0
        for n, L in zip(names, lengths):
            for ci, cam in enumerate(CAMS):
                imgs[start:start + L, ci] = f[n]["obs"][cam][:]
            episodes.append({"name": n, "seed": int(f[n].attrs["seed"]), "start": start, "length": L})
            start += L
        imgs.flush()
    meta = {"src": Path(args.src).name, "episodes": episodes, "frames": N, "cams": CAMS, "shape": list(imgs.shape),
            "seconds": round(time.time() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ["frames", "shape", "seconds"]}), "->", out)


if __name__ == "__main__":
    sys.exit(main())
