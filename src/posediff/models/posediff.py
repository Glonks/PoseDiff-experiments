"""PoseDiff: image features + timestep -> condition vector -> FiLM U-Net denoiser over keypoints.

`head.kind == "regression"` keeps the identical network but feeds it a zero input at t=0 and
trains it to output x0 directly, so diffusion can be compared with plain regression on equal terms.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config
from .diffusion import DDPM
from .encoder import ImageEncoder
from .unet import ConditionalUNet1D, TimestepEmbedding


class PoseDiff(nn.Module):
    def __init__(self, cfg: Config, target_mean, target_std):
        super().__init__()
        e, h = cfg.encoder, cfg.head
        self.kind = h.kind
        self.num_keypoints = cfg.num_keypoints
        self.x_dim = 3 * cfg.num_keypoints
        self.encoder = ImageEncoder(e.backbone, e.pretrained, e.freeze, e.pooling,
                                    (cfg.data.image_height, cfg.data.image_width), cfg.num_keypoints,
                                    e.flatten_channels, e.attn_dim, e.attn_heads)
        self.feature_proj = nn.Linear(self.encoder.out_dim, h.timestep_dim)
        self.t_embed = TimestepEmbedding(h.timestep_dim)
        self.cond = nn.Sequential(nn.Linear(2 * h.timestep_dim, h.condition_dim), nn.SiLU(),
                                  nn.Linear(h.condition_dim, h.condition_dim))
        self.unet = ConditionalUNet1D(self.x_dim, h.condition_dim, h.unet_hidden)
        self.ddpm = DDPM(h.timesteps, h.clip_x0)
        self.noise_samples = h.noise_samples
        self.register_buffer("target_mean", torch.as_tensor(target_mean, dtype=torch.float32))
        self.register_buffer("target_std", torch.as_tensor(target_std, dtype=torch.float32))

    # -- target normalization ---------------------------------------------------------------
    def normalize(self, kp: torch.Tensor) -> torch.Tensor:
        return ((kp - self.target_mean) / self.target_std).flatten(1)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(-1, self.num_keypoints, 3) * self.target_std + self.target_mean

    # -- network --------------------------------------------------------------------------
    def _denoise(self, x_t: torch.Tensor, t: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        cond = self.cond(torch.cat([feat, self.t_embed(t)], -1))
        return self.unet(x_t, cond)

    def features(self, image: torch.Tensor) -> torch.Tensor:
        return self.feature_proj(self.encoder(image))

    def loss(self, image: torch.Tensor, keypoints: torch.Tensor) -> torch.Tensor:
        feat = self.features(image)
        x0 = self.normalize(keypoints)
        if self.kind == "regression":
            t = torch.zeros(len(x0), dtype=torch.long, device=x0.device)
            return F.mse_loss(self._denoise(torch.zeros_like(x0), t, feat), x0)
        # Several noisy copies per image: the head is tiny compared to the backbone.
        r = self.noise_samples
        feat, x0 = feat.repeat_interleave(r, 0), x0.repeat_interleave(r, 0)
        t = torch.randint(0, self.ddpm.timesteps, (len(x0),), device=x0.device)
        noise = torch.randn_like(x0)
        return F.mse_loss(self._denoise(self.ddpm.q_sample(x0, t, noise), t, feat), noise)

    @torch.no_grad()
    def predict(self, image: torch.Tensor, num_samples: int = 1, generator=None) -> torch.Tensor:
        """Returns metres, (B, S, K, 3)."""
        return self.predict_from_features(self.features(image), num_samples, generator)

    @torch.no_grad()
    def predict_from_features(self, feat: torch.Tensor, num_samples: int = 1, generator=None) -> torch.Tensor:
        b = len(feat)
        if self.kind == "regression":
            t = torch.zeros(b, dtype=torch.long, device=feat.device)
            x = self._denoise(torch.zeros(b, self.x_dim, device=feat.device), t, feat)
            return self.denormalize(x).view(b, 1, self.num_keypoints, 3).expand(-1, num_samples, -1, -1)
        feat = feat.repeat_interleave(num_samples, 0)
        x = self.ddpm.sample(lambda x_t, t: self._denoise(x_t, t, feat), (len(feat), self.x_dim),
                             feat.device, generator)
        return self.denormalize(x).view(b, num_samples, self.num_keypoints, 3)
