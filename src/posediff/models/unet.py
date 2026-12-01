"""1D (MLP) U-Net over flattened keypoints, FiLM-conditioned at every level (PoseDiff Fig. 3)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()
        half = dim // 2
        self.register_buffer("freqs", torch.exp(-math.log(max_period) * torch.arange(half) / half),
                             persistent=False)
        self.mlp = nn.Sequential(nn.Linear(2 * half, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float()[:, None] * self.freqs[None]
        return self.mlp(torch.cat([args.sin(), args.cos()], -1))


class FiLMBlock(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, cond_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim_in, dim_out)
        self.fc2 = nn.Linear(dim_out, dim_out)
        self.film = nn.Linear(cond_dim, 2 * dim_out)
        self.skip = nn.Linear(dim_in, dim_out) if dim_in != dim_out else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.act(self.fc1(x)))
        scale, shift = self.film(cond).chunk(2, -1)
        return self.act(scale * h + shift) + self.skip(x)


class ConditionalUNet1D(nn.Module):
    def __init__(self, x_dim: int, cond_dim: int, hidden: list[int]):
        super().__init__()
        self.inp = nn.Linear(x_dim, hidden[0])
        self.down = nn.ModuleList(FiLMBlock(hidden[i], hidden[i + 1], cond_dim) for i in range(len(hidden) - 1))
        self.mid = FiLMBlock(hidden[-1], hidden[-1], cond_dim)
        self.up = nn.ModuleList(FiLMBlock(2 * hidden[i + 1], hidden[i], cond_dim)
                                for i in reversed(range(len(hidden) - 1)))
        self.out = nn.Linear(hidden[0], x_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        skips = []
        for block in self.down:
            h = block(h, cond)
            skips.append(h)
        h = self.mid(h, cond)
        for block in self.up:
            h = block(torch.cat([h, skips.pop()], -1), cond)
        return self.out(h)
