import torch
import torch.nn as nn

from transformers import Dinov2WithRegistersModel, Dinov2WithRegistersConfig


DINO_CHECKPOINTS = {
    'dinov2_vits14_reg': 'facebook/dinov2-with-registers-small',
    'dinov2_vitb14_reg': 'facebook/dinov2-with-registers-base',
    'dinov2_vitl14_reg': 'facebook/dinov2-with-registers-large',
}


# patch tokens laid back out as a grid, so every pooling treats a ViT exactly like a ResNet feature map;
# the class and register tokens are dropped, the patch tokens keep DINOv2's learned position embedding
class DinoTrunk(nn.Module):
    """DINOv2 (with registers) returning its last-layer patch tokens as a feature map"""

    def __init__(self, backbone: str, pretrained: bool = True):
        super().__init__()

        if backbone not in DINO_CHECKPOINTS:
            raise ValueError(f'Unknown DINO backbone {backbone}, expected one of {sorted(DINO_CHECKPOINTS)}')

        # an untrained miniature for tests, so they run offline
        self.model = (
            Dinov2WithRegistersModel.from_pretrained(DINO_CHECKPOINTS[backbone])
            if pretrained
            else Dinov2WithRegistersModel(Dinov2WithRegistersConfig(
                hidden_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=64,
                patch_size=14,
                image_size=224
            ))
        )
        self.patch_size = self.model.config.patch_size
        self.num_prefix_tokens = 1 + self.model.config.num_register_tokens

    def unfreeze_last_blocks(self, num_blocks: int):
        for block in self.model.encoder.layer[-num_blocks:]:
            block.requires_grad_(True)

        self.model.layernorm.requires_grad_(True)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[-2:]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(f'Image size {height} x {width} is not a multiple of the patch size {self.patch_size}')

        grid_height, grid_width = height // self.patch_size, width // self.patch_size

        tokens = (
            self.model(pixel_values=image)
            .last_hidden_state[:, self.num_prefix_tokens:]  # batch_size, num_patches, hidden_size
        )

        return (
            tokens
            .transpose(1, 2)
            .unflatten(-1, (grid_height, grid_width))  # batch_size, hidden_size, grid_height, grid_width
        )
