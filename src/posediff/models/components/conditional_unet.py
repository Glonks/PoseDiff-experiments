import torch
import torch.nn as nn

from .film_residual_block import FiLMResidualBlock


class ConditionalUNet(nn.Module):
    """MLP U-Net over flattened keypoints, FiLM-conditioned at every level (PoseDiff, Fig. 3)"""

    def __init__(self, input_dim: int, condition_dim: int, hidden_dims: list[int]):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, hidden_dims[0])

        self.encoder_blocks = nn.ModuleList([
            FiLMResidualBlock(hidden_dims[level], hidden_dims[level + 1], condition_dim)
            for level
            in range(len(hidden_dims) - 1)
        ])

        self.bottleneck_block = FiLMResidualBlock(hidden_dims[-1], hidden_dims[-1], condition_dim)

        self.decoder_blocks = nn.ModuleList([
            FiLMResidualBlock(2 * hidden_dims[level + 1], hidden_dims[level], condition_dim)
            for level
            in reversed(range(len(hidden_dims) - 1))
        ])

        self.output_projection = nn.Linear(hidden_dims[0], input_dim)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)

        skip_connections = []
        for encoder_block in self.encoder_blocks:
            x = encoder_block(x, condition)

            skip_connections.append(x)

        x = self.bottleneck_block(x, condition)

        for decoder_block in self.decoder_blocks:
            x = torch.cat([x, skip_connections.pop()], dim=-1)

            x = decoder_block(x, condition)

        return self.output_projection(x)
