"""Run a trained ACT checkpoint in the environment.

Chunk execution
  n_exec = k : predict a chunk of K actions, execute the first k, then predict again
               (k = K executes the whole chunk open-loop before looking again)
  temporal_ensemble : predict every step and average all chunks that cover the current step,
               with weights exp(-m * age) (ACT, Zhao et al. 2023)
  replan_on_stop : execute the chunk only until the first place where its commanded joint speed, after
               having been fast (> v_high), drops to almost zero (< v_low), plus a few steps for the arm to
               arrive, then predict again. The policy thus re-looks at the scene at the end of every motion
               segment (above the peg, after the grasp, above the hole), where the arm is still and the demos
               show how to correct a misalignment, instead of in the middle of a fast move.

Camera latency (robustness test)
  The joint state is always current; the images given to the policy come from `latency_steps`
  control periods earlier (a buffer of past frames), as on a real robot whose camera pipeline lags.
"""
import time
from collections import deque

import numpy as np
import torch

from .act import ACT, ACTConfig
from .device import pick_device
from .features import FrozenEncoder, to_tensor

CAMS = ["front", "wrist"]


class ACTPolicy:
    def __init__(self, ckpt_path, n_exec: int = 10, temporal_ensemble: bool = False, te_m: float = 0.01,
                 latency_steps: int = 0, threads: int = 4, device: str = "cpu", replan_on_stop: bool = False,
                 v_high_deg: float = 0.5, v_low_deg: float = 0.1, settle_steps: int = 3, min_exec: int = 4):
        torch.set_num_threads(threads)
        self.dev = pick_device(device)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ACTConfig(**ck["cfg"])
        self.model = ACT(self.cfg)
        self.model.load_state_dict(ck["model"])
        self.model.to(self.dev).eval()
        self.encoder = FrozenEncoder().to(self.dev)
        self.stats = {k: np.asarray(v, np.float32) for k, v in ck["stats"].items()}
        self.wrist_mount = ck.get("wrist_mount", "back")            # scene camera the policy was trained with
        self.n_exec = max(1, min(n_exec, self.cfg.chunk))
        self.te = temporal_ensemble
        self.te_m = te_m
        self.latency_steps = latency_steps
        self.replan_on_stop = replan_on_stop
        self.v_high, self.v_low = np.deg2rad(v_high_deg), np.deg2rad(v_low_deg)
        self.settle_steps, self.min_exec = settle_steps, min_exec
        self.reset()

    def reset(self):
        self.queue: list[np.ndarray] = []
        self.t = 0
        self.history: list[tuple[int, np.ndarray]] = []           # (start step, chunk) for TE
        self.frames: deque = deque(maxlen=self.latency_steps + 1)
        self.used_image_age: list[float] = []                     # t_state - t_image actually used
        self.infer_times: list[float] = []

    @torch.inference_mode()
    def predict_chunk(self, obs: dict) -> np.ndarray:
        t0 = time.perf_counter()
        imgs = np.stack([obs["img_front"], obs["img_wrist"]])
        feats = self.encoder(to_tensor(imgs).to(self.dev)).reshape(1, -1, self.cfg.feat_dim)
        s = np.r_[obs["qpos"], obs["gripper"]].astype(np.float32)
        s = (s - self.stats["state_mean"]) / self.stats["state_std"]
        raw = None
        if self.cfg.kp_per_cam > 0:                                # (1, cams, 3, H, W) in [0, 1]
            raw = to_tensor(imgs).to(self.dev)[None]
        pred, _, _ = self.model(feats, torch.from_numpy(s)[None].to(self.dev), imgs=raw)
        a = pred[0].cpu().numpy() * self.stats["action_std"] + self.stats["action_mean"]
        self.infer_times.append(time.perf_counter() - t0)
        return a

    def exec_length(self, chunk: np.ndarray) -> int:
        """How many actions of a predicted chunk to execute before predicting again."""
        if not self.replan_on_stop:
            return self.n_exec
        speed = np.abs(np.diff(chunk[:, :6], axis=0)).max(axis=1)     # rad per control step, step i -> i+1
        fast = False
        for i, v in enumerate(speed):
            if v > self.v_high:
                fast = True
            elif fast and v < self.v_low and i + 1 >= self.min_exec:
                return min(self.n_exec, i + 1 + self.settle_steps)
        return self.n_exec

    def delayed(self, obs: dict) -> dict:
        """Joint state from now, images from `latency_steps` periods ago (oldest available at start)."""
        self.frames.append({k: obs[k] for k in ["img_front", "img_wrist", "t_front", "t_wrist"]})
        old = self.frames[0]
        o = dict(obs)
        o.update(old)
        self.used_image_age.append(obs["t_state"] - old["t_front"])
        return o

    def __call__(self, obs: dict, k: int | None = None) -> np.ndarray:
        o = self.delayed(obs)
        if self.te:
            self.history.append((self.t, self.predict_chunk(o)))
            self.history = [(s, c) for s, c in self.history if self.t - s < self.cfg.chunk]
            acts = np.stack([c[self.t - s] for s, c in self.history])       # oldest first
            w = np.exp(-self.te_m * np.arange(len(acts)))
            a = (acts * w[:, None]).sum(0) / w.sum()
        else:
            if not self.queue:
                chunk = self.predict_chunk(o)
                self.queue = list(chunk[: self.exec_length(chunk)])
            a = self.queue.pop(0).copy()
        self.t += 1
        a = a.copy()
        a[6] = 1.0 if a[6] > 0.5 else 0.0          # the demos only use open (0) / closed (1)
        return a
