import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from typing import Optional

from ..config import Config
from .components import DDPM, ImageEncoder, ConditionalUNet, TimestepEmbedder


# the regression head is the same network given a zero input at t = 0 and trained to output x0,
# so diffusion and plain regression are compared on equal terms
class PoseDiff(nn.Module):
    """Image features and timestep condition a FiLM U-Net that denoises 3D keypoints"""

    def __init__(self, config: Config, target_mean: np.ndarray, target_std: np.ndarray, device: str = 'cpu'):
        super().__init__()

        self.device = device
        self.config = config
        self.kind = config.head.kind
        self.num_keypoints = config.num_keypoints
        self.keypoint_dim = 3 * config.num_keypoints
        self.noise_samples = config.head.noise_samples

        self.encoder = ImageEncoder(
            config.encoder.backbone,
            config.encoder.pretrained,
            config.encoder.freeze,
            config.encoder.trainable_blocks,
            config.encoder.pooling,
            (config.data.image_height, config.data.image_width),
            config.num_keypoints,
            config.encoder.flatten_channels,
            config.encoder.attention_dim,
            config.encoder.num_heads
        )
        self.feature_projection = nn.Linear(self.encoder.output_dim, config.head.timestep_dim)

        self.timestep_embedder = TimestepEmbedder(config.head.timestep_dim)

        self.condition_mlp = nn.Sequential(
            nn.Linear(2 * config.head.timestep_dim, config.head.condition_dim),
            nn.SiLU(),
            nn.Linear(config.head.condition_dim, config.head.condition_dim),
        )

        self.unet = ConditionalUNet(self.keypoint_dim, config.head.condition_dim, config.head.hidden_dims)

        self.ddpm = DDPM(config.head.num_timesteps, config.head.clip_x0)

        self.register_buffer('target_mean', torch.as_tensor(target_mean, dtype=torch.float32))
        self.register_buffer('target_std', torch.as_tensor(target_std, dtype=torch.float32))

        self.to(device)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = 'cpu') -> 'PoseDiff':
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)

        model = cls(checkpoint['config'], checkpoint['target_mean'], checkpoint['target_std'], device)
        model.load_state_dict(checkpoint['model'])

        return model.eval()

    def normalize(self, keypoints: torch.Tensor) -> torch.Tensor:
        return (
            ((keypoints - self.target_mean) / self.target_std)
            .flatten(1)  # batch_size, keypoint_dim
        )

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return (
            x.view(-1, self.num_keypoints, 3) * self.target_std +
            self.target_mean
        )

    def features(self, image: torch.Tensor) -> torch.Tensor:
        return self.feature_projection(self.encoder(image))  # batch_size, timestep_dim

    def denoise(self, noisy_keypoints: torch.Tensor, timesteps: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        condition = self.condition_mlp(torch.cat([features, self.timestep_embedder(timesteps)], dim=-1))

        return self.unet(noisy_keypoints, condition)

    def compute_loss(self, image: torch.Tensor, keypoints: torch.Tensor) -> torch.Tensor:
        features = self.features(image)
        x0 = self.normalize(keypoints)

        if self.kind == 'regression':
            timesteps = torch.zeros(len(x0), dtype=torch.long, device=x0.device)

            return F.mse_loss(self.denoise(torch.zeros_like(x0), timesteps, features), x0)

        features = features.repeat_interleave(self.noise_samples, dim=0)
        x0 = x0.repeat_interleave(self.noise_samples, dim=0)  # batch_size * noise_samples, keypoint_dim

        timesteps = torch.randint(0, self.ddpm.num_timesteps, (len(x0),), device=x0.device)
        noise = torch.randn_like(x0)

        predicted_noise = self.denoise(self.ddpm.add_noise(x0, timesteps, noise), timesteps, features)

        return F.mse_loss(predicted_noise, noise)

    def predict(
        self,
        features: torch.Tensor,
        num_samples: int = 1,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        batch_size = len(features)

        if self.kind == 'regression':
            timesteps = torch.zeros(batch_size, dtype=torch.long, device=features.device)
            zeros = torch.zeros(batch_size, self.keypoint_dim, device=features.device)

            return (
                self.denormalize(self.denoise(zeros, timesteps, features))
                .view(batch_size, 1, self.num_keypoints, 3)
                .expand(-1, num_samples, -1, -1)  # batch_size, num_samples, num_keypoints, 3
            )

        features = features.repeat_interleave(num_samples, dim=0)

        x0 = self.ddpm.sample(
            lambda noisy_keypoints, timesteps: self.denoise(noisy_keypoints, timesteps, features),
            (len(features), self.keypoint_dim),
            features.device,
            generator
        )

        return (
            self.denormalize(x0)
            .view(batch_size, num_samples, self.num_keypoints, 3)  # batch_size, num_samples, num_keypoints, 3
        )
