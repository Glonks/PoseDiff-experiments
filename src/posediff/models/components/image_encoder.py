import math
import torch
import torch.nn as nn

from torchvision import models

from .dino_trunk import DinoTrunk


def sincos_position_encoding_2d(height: int, width: int, embedding_dim: int) -> torch.Tensor:
    quarter_dim = embedding_dim // 4
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(quarter_dim) / quarter_dim)

    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing='ij'
    )

    encodings = []
    for coordinate in (rows.flatten(), columns.flatten()):
        arguments = coordinate[:, None] * frequencies[None]

        encodings += [arguments.sin(), arguments.cos()]

    return torch.cat(encodings, dim=-1)  # height * width, embedding_dim


# every pooling sees the same feature map, so pooling is the only thing that changes between them
class ImageEncoder(nn.Module):
    """ResNet (stride 32) or DINOv2 (patch 14) trunk and a pooling of its feature map into one feature vector"""

    def __init__(
        self,
        backbone: str,
        pretrained: bool,
        freeze: bool,
        trainable_blocks: int,
        pooling: str,
        image_size: tuple[int, int],
        num_keypoints: int,
        flatten_channels: int = 64,
        attention_dim: int = 256,
        num_heads: int = 8
    ):
        super().__init__()

        if pooling not in {'gap', 'flatten', 'attention'}:
            raise ValueError(f'Unknown pooling {pooling}')

        self.freeze = freeze
        self.pooling = pooling

        if backbone.startswith('dino'):
            self.trunk = DinoTrunk(backbone, pretrained)
        else:
            resnet = getattr(models, backbone)(weights='DEFAULT' if pretrained else None)
            self.trunk = nn.Sequential(*list(resnet.children())[:-2])  # drop avgpool and fc

        if freeze:
            self.trunk.requires_grad_(False)

        if trainable_blocks:
            if not (freeze and isinstance(self.trunk, DinoTrunk)):
                raise ValueError('trainable_blocks needs a frozen DINO trunk')

            self.trunk.unfreeze_last_blocks(trainable_blocks)

        with torch.no_grad():
            num_channels, grid_height, grid_width = self.trunk(torch.zeros(1, 3, *image_size)).shape[1:]

        if pooling == 'gap':
            self.output_dim = num_channels

        elif pooling == 'flatten':
            self.channel_reduction = nn.Sequential(
                nn.Conv2d(num_channels, flatten_channels, 1),
                nn.BatchNorm2d(flatten_channels),
                nn.ReLU(),
            )

            self.output_dim = flatten_channels * grid_height * grid_width

        else:
            self.token_projection = nn.Linear(num_channels, attention_dim)
            self.register_buffer(
                'position_encoding',
                sincos_position_encoding_2d(grid_height, grid_width, attention_dim),
                persistent=False
            )

            self.keypoint_queries = nn.Parameter(torch.randn(num_keypoints, attention_dim) * 0.02)
            self.cross_attention = nn.MultiheadAttention(attention_dim, num_heads, batch_first=True)
            self.norm = nn.LayerNorm(attention_dim)

            self.output_dim = num_keypoints * attention_dim

    def train(self, mode: bool = True):
        super().train(mode)

        # a frozen trunk keeps its BatchNorm statistics fixed
        if self.freeze:
            self.trunk.eval()

        return self

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # a frozen trunk records no graph unless the image itself requires grad (saliency maps)
        feature_map = self.trunk(image)  # batch_size, num_channels, grid_height, grid_width

        if self.pooling == 'gap':
            return feature_map.mean(dim=(2, 3))  # batch_size, num_channels

        if self.pooling == 'flatten':
            return (
                self.channel_reduction(feature_map)
                .flatten(1)  # batch_size, flatten_channels * grid_height * grid_width
            )

        queries, attended, _ = self._attend(feature_map, need_weights=False)

        return (
            self.norm(attended + queries)
            .flatten(1)  # batch_size, num_keypoints * attention_dim
        )

    def attention_maps(self, image: torch.Tensor) -> torch.Tensor:
        """Where each keypoint query looks, averaged over heads"""
        if self.pooling != 'attention':
            raise ValueError(f'{self.pooling} pooling has no attention maps')

        feature_map = self.trunk(image)
        _, _, weights = self._attend(feature_map, need_weights=True)

        return weights.unflatten(-1, feature_map.shape[2:])  # batch_size, num_keypoints, grid_height, grid_width

    def _attend(
        self,
        feature_map: torch.Tensor,
        need_weights: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        tokens = (
            feature_map
            .flatten(2)
            .transpose(1, 2)  # batch_size, grid_height * grid_width, num_channels
        )
        tokens = self.token_projection(tokens) + self.position_encoding  # batch_size, num_tokens, attention_dim

        queries = (
            self.keypoint_queries
            .unsqueeze(0)
            .expand(feature_map.shape[0], -1, -1)  # batch_size, num_keypoints, attention_dim
        )

        attended, weights = self.cross_attention(queries, tokens, tokens, need_weights=need_weights)

        return queries, attended, weights
