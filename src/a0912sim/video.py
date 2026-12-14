"""Side-by-side episode videos: overview camera | front camera | wrist camera, with a caption bar."""
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .scene import FRONT_CAM, WRIST_CAM

H = 360


class EpisodeVideo:
    def __init__(self, env, path: Path, fps: int = 20):
        self.env = env
        self.path = Path(path)
        self.fps = fps
        self.r_wide = mujoco.Renderer(env.m, H, 480)
        self.r_sq = mujoco.Renderer(env.m, H, H)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.45, 0.0, 0.15]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.45, 150, -25
        self.frames = []

    def add(self, caption: str = "", obs: dict | None = None):
        """Render the current state. If obs carries the policy's 128 px images, show those
        (upscaled) so the video shows exactly what the policy saw, including any latency."""
        d = self.env.d
        self.r_wide.update_scene(d, self.cam)
        wide = self.r_wide.render()
        panels = [wide]
        for cam in (FRONT_CAM, WRIST_CAM):
            key = f"img_{cam}"
            if obs is not None and key in obs:
                img = np.asarray(Image.fromarray(obs[key]).resize((H, H), Image.NEAREST))
            else:
                self.r_sq.update_scene(d, cam)
                img = self.r_sq.render()
            panels.append(img)
        frame = np.concatenate(panels, axis=1)
        bar = Image.new("RGB", (frame.shape[1], 32), (20, 20, 20))
        ImageDraw.Draw(bar).text((8, 9), caption, fill=(235, 235, 235))
        self.frames.append(np.concatenate([np.asarray(bar), frame], axis=0))

    def save(self, hold_last_s: float = 0.5):
        if not self.frames:
            return
        self.frames += [self.frames[-1]] * int(hold_last_s * self.fps)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(self.path, self.frames, fps=self.fps, macro_block_size=8)
        self.frames = []

    def close(self):
        self.r_wide.close()
        self.r_sq.close()
