"""Action Chunking with Transformers (ACT, Zhao et al. 2023), compact re-implementation.

Inputs per step : precomputed image tokens of 2 cameras (2 x 64 tokens, 256-d), robot state (7),
                  optionally keypoint tokens from a small trainable CNN on the raw images (kp_per_cam > 0)
Output          : a chunk of K future actions (K x 7): 6 joint targets + gripper command

Training is a conditional VAE: a small transformer encodes (state, true action chunk) into a
latent z (style variable); the policy transformer decodes the chunk from (z, state, image tokens).
At test time z = 0 (the prior mean). Loss = L1(action chunk) + beta * KL(q(z) || N(0, I)).
"""
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ACTConfig:
    state_dim: int = 7
    act_dim: int = 7
    feat_dim: int = 256
    n_cams: int = 2
    n_tokens: int = 64           # per camera (8 x 8)
    chunk: int = 40              # 2 s at 20 Hz
    d_model: int = 256
    n_heads: int = 8
    ffn: int = 1024
    enc_layers: int = 4
    dec_layers: int = 2
    vae_layers: int = 2
    latent: int = 32
    dropout: float = 0.1
    kl_weight: float = 10.0
    kp_per_cam: int = 0          # > 0: add trainable spatial-softmax keypoints from the raw images

    def to_dict(self):
        return asdict(self)


def _encoder(cfg: ACTConfig, n: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.n_heads, cfg.ffn, cfg.dropout,
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)


class KeypointEncoder(nn.Module):
    """Small CNN on a raw 128 x 128 image -> k heat maps on a 32 x 32 grid -> spatial softmax ->
    k expected (x, y) image coordinates in [-1, 1] (sub-cell precision), each embedded as a token.
    Trained end to end with the policy; unlike the frozen ImageNet tokens (16 px per token) it can
    learn to locate the peg, the hole and the fingers to about a pixel."""

    def __init__(self, k: int, d: int):
        super().__init__()

        def block(cin, cout, ks, st):
            return [nn.Conv2d(cin, cout, ks, st, ks // 2), nn.GroupNorm(8, cout), nn.ReLU()]

        self.net = nn.Sequential(*block(3, 32, 5, 2), *block(32, 64, 3, 2), *block(64, 64, 3, 1),
                                 *block(64, 64, 3, 1), nn.Conv2d(64, k, 1))
        self.log_temp = nn.Parameter(torch.zeros(1))
        g = torch.linspace(-1, 1, 32)
        yy, xx = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("coords", torch.stack([xx.flatten(), yy.flatten()], -1), persistent=False)
        self.proj = nn.Linear(2, d)
        self.kp_emb = nn.Parameter(torch.randn(1, k, d) * 0.02)

    def forward(self, img):
        h = self.net(img * 2 - 1).flatten(2)                     # (B, k, 1024)
        att = torch.softmax(h / self.log_temp.exp(), dim=-1)
        xy = att @ self.coords                                   # (B, k, 2)
        return self.proj(xy) + self.kp_emb


class ACT(nn.Module):
    def __init__(self, cfg: ACTConfig):
        super().__init__()
        self.cfg = c = cfg
        d = c.d_model
        # --- CVAE encoder (training only)
        self.vae_cls = nn.Parameter(torch.zeros(1, 1, d))
        self.vae_state = nn.Linear(c.state_dim, d)
        self.vae_act = nn.Linear(c.act_dim, d)
        self.vae_pos = nn.Parameter(torch.randn(1, c.chunk + 2, d) * 0.02)
        self.vae_enc = _encoder(c, c.vae_layers)
        self.vae_out = nn.Linear(d, 2 * c.latent)
        # --- policy
        self.feat_norm = nn.LayerNorm(c.feat_dim)
        self.feat_proj = nn.Linear(c.feat_dim, d)
        self.img_pos = nn.Parameter(torch.randn(1, c.n_cams * c.n_tokens, d) * 0.02)  # cam x grid
        self.state_proj = nn.Linear(c.state_dim, d)
        self.latent_proj = nn.Linear(c.latent, d)
        self.extra_pos = nn.Parameter(torch.randn(1, 2, d) * 0.02)
        if c.kp_per_cam > 0:
            self.kp = nn.ModuleList([KeypointEncoder(c.kp_per_cam, d) for _ in range(c.n_cams)])
        self.encoder = _encoder(c, c.enc_layers)
        dec_layer = nn.TransformerDecoderLayer(d, c.n_heads, c.ffn, c.dropout, batch_first=True,
                                               norm_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, c.dec_layers)
        self.queries = nn.Parameter(torch.randn(1, c.chunk, d) * 0.02)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c.act_dim))

    def encode_latent(self, state, actions, pad):
        B = state.shape[0]
        tok = torch.cat([self.vae_cls.expand(B, -1, -1), self.vae_state(state)[:, None],
                         self.vae_act(actions)], dim=1) + self.vae_pos
        mask = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=pad.device), pad], dim=1)
        h = self.vae_enc(tok, src_key_padding_mask=mask)
        mu, logvar = self.vae_out(h[:, 0]).chunk(2, dim=-1)
        return mu, logvar

    def forward(self, feats, state, actions=None, pad=None, imgs=None):
        """feats (B, n_cams*n_tokens, feat_dim), state (B, 7), actions (B, K, 7), pad (B, K) bool
        (True = padded step past the end of the episode), imgs (B, n_cams, 3, H, W) in [0, 1]
        (only with kp_per_cam > 0)."""
        B = state.shape[0]
        if actions is not None:
            mu, logvar = self.encode_latent(state, actions, pad)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        else:
            mu = logvar = None
            z = torch.zeros(B, self.cfg.latent, device=state.device)
        img = self.feat_proj(self.feat_norm(feats)) + self.img_pos
        extra = torch.stack([self.latent_proj(z), self.state_proj(state)], dim=1) + self.extra_pos
        tokens = [extra, img]
        if self.cfg.kp_per_cam > 0:
            tokens += [enc(imgs[:, i]) for i, enc in enumerate(self.kp)]
        mem = self.encoder(torch.cat(tokens, dim=1))
        out = self.decoder(self.queries.expand(B, -1, -1), mem)
        return self.head(out), mu, logvar

    def loss(self, feats, state, actions, pad, imgs=None):
        pred, mu, logvar = self(feats, state, actions, pad, imgs)
        valid = (~pad).unsqueeze(-1).float()
        l1 = (F.l1_loss(pred, actions, reduction="none") * valid).sum() / (valid.sum() * actions.shape[-1])
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
        return l1 + self.cfg.kl_weight * kl, {"l1": l1.item(), "kl": kl.item()}
