import torch
import torch.nn as nn


class FiLMResidualBlock(nn.Module):
    """Two linear layers modulated by FiLM (Perez et al., 2018), with a residual connection"""

    def __init__(self, input_dim: int, output_dim: int, condition_dim: int):
        super().__init__()

        self.linear_1 = nn.Linear(input_dim, output_dim)
        self.linear_2 = nn.Linear(output_dim, output_dim)
        self.activation = nn.SiLU()

        self.film = nn.Linear(condition_dim, 2 * output_dim)

        self.residual = (
            nn.Linear(input_dim, output_dim)
            if input_dim != output_dim
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)

        x = self.linear_2(self.activation(self.linear_1(x)))

        scale, shift = self.film(condition).chunk(2, dim=-1)
        x = self.activation(scale * x + shift)

        return x + residual
