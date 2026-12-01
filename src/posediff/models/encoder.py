"""Image encoders. All variants share one ResNet feature map (stride 32) and differ only in how
that map is summarised into a condition vector, so pooling is the only thing that changes."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torchvision import models


def sincos_2d(h: int, w: int, dim: int) -> torch.Tensor:
    """Fixed 2D sine-cosine positional encoding, (h*w, dim)."""
    quarter = dim // 4
    freqs = torch.exp(-math.log(10000.0) * torch.arange(quarter) / quarter)
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                            indexing="ij")
    parts = []
    for coord in (ys.flatten(), xs.flatten()):
        a = coord[:, None] * freqs[None]
        parts += [a.sin(), a.cos()]
    return torch.cat(parts, -1)


class ImageEncoder(nn.Module):
    def __init__(self, backbone: str, pretrained: bool, freeze: bool, pooling: str, image_hw: tuple[int, int],
                 num_keypoints: int, flatten_channels: int = 64, attn_dim: int = 256, attn_heads: int = 8):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        net = getattr(models, backbone)(weights=weights)
        self.trunk = nn.Sequential(*list(net.children())[:-2])  # drop avgpool + fc
        self.freeze = freeze
        if freeze:
            self.trunk.requires_grad_(False)
        with torch.no_grad():
            c, h, w = self.trunk(torch.zeros(1, 3, *image_hw)).shape[1:]
        self.grid_hw = (h, w)
        self.pooling = pooling

        if pooling == "gap":
            self.out_dim = c
        elif pooling == "flatten":
            self.reduce = nn.Sequential(nn.Conv2d(c, flatten_channels, 1), nn.BatchNorm2d(flatten_channels), nn.ReLU())
            self.out_dim = flatten_channels * h * w
        elif pooling == "attn":
            self.proj = nn.Linear(c, attn_dim)
            self.register_buffer("pos", sincos_2d(h, w, attn_dim), persistent=False)
            self.queries = nn.Parameter(torch.randn(num_keypoints, attn_dim) * 0.02)
            self.attn = nn.MultiheadAttention(attn_dim, attn_heads, batch_first=True)
            self.norm = nn.LayerNorm(attn_dim)
            self.out_dim = num_keypoints * attn_dim
        else:
            raise ValueError(f"unknown pooling {pooling}")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.trunk.eval()  # keep frozen BatchNorm statistics fixed
        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            with torch.no_grad():
                fmap = self.trunk(image)
        else:
            fmap = self.trunk(image)
        if self.pooling == "gap":
            return fmap.mean((2, 3))
        if self.pooling == "flatten":
            return self.reduce(fmap).flatten(1)
        tokens = self.proj(fmap.flatten(2).transpose(1, 2)) + self.pos
        q = self.queries.unsqueeze(0).expand(image.shape[0], -1, -1)
        out, _ = self.attn(q, tokens, tokens, need_weights=False)
        return self.norm(out + q).flatten(1)
