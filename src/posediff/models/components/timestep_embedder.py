import math
import torch
import torch.nn as nn


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep encoding followed by an MLP"""

    def __init__(self, embedding_dim: int, max_period: float = 10000.0):
        super().__init__()

        half_dim = embedding_dim // 2
        frequencies = torch.exp(-math.log(max_period) * torch.arange(half_dim) / half_dim)
        self.register_buffer('frequencies', frequencies, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(2 * half_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        arguments = timesteps.float()[:, None] * self.frequencies[None]  # batch_size, half_dim

        encoding = torch.cat([arguments.sin(), arguments.cos()], dim=-1)  # batch_size, 2 * half_dim

        return self.mlp(encoding)
