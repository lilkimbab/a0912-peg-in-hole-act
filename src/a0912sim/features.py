"""Frozen image encoder: ImageNet ResNet18 up to layer3 -> 8 x 8 spatial tokens (256 channels).

Why layer3 and not the last layer: the cameras render 128 x 128 px, where layer4 would leave a
4 x 4 grid (one token per 32 px) — too coarse for millimetre alignment. layer3 keeps an 8 x 8 grid
(one token per 16 px) and costs ~25 % less compute. The encoder is frozen, so its features can be
computed once for the whole dataset; augmentation is done by precomputing features of a few
randomly cropped / brightness-shifted copies of every frame.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
N_TOKENS = 64          # 8 x 8
FEAT_DIM = 256


class FrozenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.body = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        """imgs: (B, 3, 128, 128) float in [0, 1] -> (B, 64, 256) tokens (row-major 8 x 8 grid)."""
        x = (imgs - IMAGENET_MEAN.to(imgs.device)) / IMAGENET_STD.to(imgs.device)
        f = self.body(x)                                   # (B, 256, 8, 8)
        return f.flatten(2).transpose(1, 2).contiguous()


def to_tensor(imgs_uint8: np.ndarray) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(imgs_uint8)).permute(0, 3, 1, 2).float() / 255.0


def augment(x: torch.Tensor, gen: torch.Generator, scale=(0.85, 1.0), bright=0.2,
            contrast=0.2) -> torch.Tensor:
    """Random square crop (zoom + shift) resized back to the input size, then brightness and
    contrast jitter. Independent parameters per image. x: (B, 3, H, W) in [0, 1]."""
    B, _, H, W = x.shape
    s = torch.empty(B).uniform_(*scale, generator=gen).sqrt()          # side fraction
    cx = (torch.rand(B, generator=gen) * 2 - 1) * (1 - s)             # centre in [-1+s, 1-s]
    cy = (torch.rand(B, generator=gen) * 2 - 1) * (1 - s)
    theta = torch.zeros(B, 2, 3)
    theta[:, 0, 0], theta[:, 1, 1] = s, s
    theta[:, 0, 2], theta[:, 1, 2] = cx, cy
    grid = F.affine_grid(theta.to(x.device), list(x.shape), align_corners=False)
    y = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    b = (1 + (torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1) * bright).to(x.device)
    c = (1 + (torch.rand(B, 1, 1, 1, generator=gen) * 2 - 1) * contrast).to(x.device)
    mean = y.mean(dim=(1, 2, 3), keepdim=True)
    return ((y - mean) * c + mean * b).clamp(0, 1)
