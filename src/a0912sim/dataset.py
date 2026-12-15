"""Training samples for ACT: (image tokens at t, state at t, action chunk t..t+K-1, padding mask)."""
import json
from pathlib import Path

import h5py
import numpy as np
import torch


class ChunkDataset(torch.utils.data.Dataset):
    def __init__(self, demos: str | Path, feat_dir: str | Path, chunk: int, use_aug: bool = True,
                 seed: int = 0, img_dir: str | Path | None = None):
        feat_dir = Path(feat_dir)
        self.meta = json.loads((feat_dir / "meta.json").read_text())
        # (N, C, cams, 64, 256) fp16. Read with plain file reads, not a memory map: on Windows the mapped pages
        # pile up in the process working set (4.6 GB), and with little free RAM the integrated GPU then fails
        # to allocate (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY). Page-cache reads are released by the OS instead.
        self.feat_path = feat_dir / "feats.npy"
        mm = np.load(self.feat_path, mmap_mode="r")
        self.feat_shape, self.feat_offset = mm.shape, mm.offset
        del mm
        self.frame_bytes = int(np.prod(self.feat_shape[2:])) * 2
        self._fh = None
        # optional raw images (for the keypoint CNN), same frame order as the features
        self.img_path, self._ih = None, None
        if img_dir is not None:
            im_meta = json.loads((Path(img_dir) / "meta.json").read_text())
            assert [(e["name"], e["start"], e["length"]) for e in im_meta["episodes"]] == \
                   [(e["name"], e["start"], e["length"]) for e in self.meta["episodes"]], "image/feature frames differ"
            self.img_path = Path(img_dir) / "imgs.npy"
            mm = np.load(self.img_path, mmap_mode="r")
            self.img_shape, self.img_offset = mm.shape, mm.offset
            del mm
            self.img_bytes = int(np.prod(self.img_shape[1:]))
        self.copies = self.meta["copies"] if use_aug else 1
        self.chunk = chunk
        self.rng = np.random.default_rng(seed)
        self.state, self.action, self.index = [], [], []
        with h5py.File(demos, "r") as f:
            for e, ep in enumerate(self.meta["episodes"]):
                g = f[ep["name"]]
                s = np.concatenate([g["obs/qpos"][:], g["obs/gripper"][:]], axis=1).astype(np.float32)
                a = g["action"][:].astype(np.float32)
                assert len(a) == ep["length"]
                self.state.append(s)
                self.action.append(a)
                self.index += [(e, t) for t in range(len(a))]
        allS, allA = np.concatenate(self.state), np.concatenate(self.action)
        self.stats = {"state_mean": allS.mean(0), "state_std": np.maximum(allS.std(0), 1e-3),
                      "action_mean": allA.mean(0), "action_std": np.maximum(allA.std(0), 1e-3)}

    def read_feat(self, frame: int, copy: int) -> np.ndarray:
        if self._fh is None:
            self._fh = open(self.feat_path, "rb", buffering=0)
        self._fh.seek(self.feat_offset + (frame * self.feat_shape[1] + copy) * self.frame_bytes)
        buf = self._fh.read(self.frame_bytes)
        return np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(-1, self.feat_shape[-1])

    def read_img(self, frame: int) -> np.ndarray:
        if self._ih is None:
            self._ih = open(self.img_path, "rb", buffering=0)
        self._ih.seek(self.img_offset + frame * self.img_bytes)
        return np.frombuffer(self._ih.read(self.img_bytes), dtype=np.uint8).reshape(self.img_shape[1:])

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        e, t = self.index[i]
        ep = self.meta["episodes"][e]
        c = int(self.rng.integers(self.copies))
        f = self.read_feat(ep["start"] + t, c)
        st = self.stats
        s = (self.state[e][t] - st["state_mean"]) / st["state_std"]
        a = self.action[e][t:t + self.chunk]
        n = len(a)
        if n < self.chunk:                                     # pad past the episode end
            a = np.concatenate([a, np.repeat(a[-1:], self.chunk - n, 0)])
        a = (a - st["action_mean"]) / st["action_std"]
        pad = np.arange(self.chunk) >= n
        out = (torch.from_numpy(f), torch.from_numpy(s.astype(np.float32)),
               torch.from_numpy(a.astype(np.float32)), torch.from_numpy(pad))
        if self.img_path is not None:                           # (cams, H, W, 3) uint8
            out += (torch.from_numpy(self.read_img(ep["start"] + t).copy()),)
        return out
