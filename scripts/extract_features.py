"""Precompute frozen ResNet18-layer3 tokens for every demo frame (clean copy + augmented copies).

    uv run python scripts/extract_features.py --copies 4                 # all demos, ~4.6 GB
    uv run python scripts/extract_features.py --episodes 0-1 --copies 1  # overfit test

Output: <out>/feats.npy  float16 memmap (frames, copies, cameras=2, 64 tokens, 256)
        <out>/meta.json  episode offsets, copies, augmentation settings
Copy 0 is the clean image (what the policy sees at test time); copies 1.. are augmented.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from a0912sim.device import pick_device  # noqa: E402
from a0912sim.features import FEAT_DIM, N_TOKENS, FrozenEncoder, augment, to_tensor  # noqa: E402

CAMS = ["img_front", "img_wrist"]


def parse_range(s: str | None, n: int) -> list[int]:
    if s is None:
        return list(range(n))
    a, b = s.split("-") if "-" in s else (s, s)
    return list(range(int(a), int(b) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "outputs" / "data" / "demos.hdf5"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--episodes", default=None, help="e.g. 0-1 (default: all)")
    ap.add_argument("--copies", type=int, default=4, help="1 clean + (copies-1) augmented")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | xpu")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    dev = pick_device(args.device)
    print("device", dev, flush=True)

    with h5py.File(args.src, "r") as f:
        names = sorted(k for k in f.keys() if k.startswith("episode_"))
        sel = [names[i] for i in parse_range(args.episodes, len(names))]
        lengths = [int(f[n].attrs["length"]) for n in sel]
        out = Path(args.out or ROOT / "outputs" / "features" /
                   f"{'all' if args.episodes is None else 'ep' + args.episodes}_c{args.copies}")
        out.mkdir(parents=True, exist_ok=True)
        N = sum(lengths)
        feats = np.lib.format.open_memmap(out / "feats.npy", mode="w+", dtype=np.float16,
                                          shape=(N, args.copies, len(CAMS), N_TOKENS, FEAT_DIM))
        enc = FrozenEncoder().to(dev)
        gen = torch.Generator().manual_seed(args.seed)
        t0, done, start = time.time(), 0, 0
        episodes = []
        for name, L in zip(sel, lengths):
            episodes.append({"name": name, "seed": int(f[name].attrs["seed"]), "start": start, "length": L})
            for ci, cam in enumerate(CAMS):
                imgs = f[name]["obs"][cam][:]
                for b in range(0, L, args.batch):
                    x = to_tensor(imgs[b:b + args.batch]).to(dev)
                    n = len(x)
                    for c in range(args.copies):
                        xc = x if c == 0 else augment(x, gen)
                        # Always run the encoder on full batches: on the Intel GPU, oneDNN failed to build the
                        # convolution for one particular short batch (26 images). Pad with copies of the last
                        # image and drop their outputs (padding comes after augmentation, so the random stream
                        # and the features of the real images are unchanged).
                        if n < args.batch:
                            xc = torch.cat([xc, xc[-1:].expand(args.batch - n, -1, -1, -1)])
                        feats[start + b:start + b + n, c, ci] = enc(xc)[:n].cpu().numpy().astype(np.float16)
            start += L
            done += 1
            if done % 10 == 0 or done == len(sel):
                el = time.time() - t0
                print(f"{done}/{len(sel)} episodes, {el:.0f} s, eta {el / done * (len(sel) - done):.0f} s",
                      flush=True)
        feats.flush()
    meta = {"src": str(Path(args.src).name), "episodes": episodes, "frames": N, "copies": args.copies,
            "cams": CAMS, "encoder": "torchvision resnet18 IMAGENET1K_V1, up to layer3, frozen",
            "tokens": N_TOKENS, "feat_dim": FEAT_DIM,
            "augment": {"crop_area": [0.85, 1.0], "brightness": 0.2, "contrast": 0.2, "seed": args.seed},
            "seconds": round(time.time() - t0, 1), "device": str(dev)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ["frames", "copies", "seconds"]}), "->", out)


if __name__ == "__main__":
    main()
