import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from typing import Optional

from ..config import Config, PoseOutput
from .components import (
    DDPM,
    ImageEncoder,
    KeypointOutput,
    ConditionalUNet,
    KinematicOutput,
    TimestepEmbedder
)


def build_pose_output(config: Config) -> KeypointOutput | KinematicOutput:
    if config.head.output == PoseOutput.kinematics:
        return KinematicOutput(config.keypoint_names)

    return KeypointOutput(config.num_keypoints)


# the regression head is the same network given a zero input at t = 0 and trained to output x0,
# so diffusion and plain regression are compared on equal terms; both work on the standardized
# vector of the pose output (keypoints, or joint angles and base pose)
class PoseDiff(nn.Module):
    """Image features and timestep condition a FiLM U-Net that denoises a pose vector"""

    def __init__(self, config: Config, target_mean: np.ndarray, target_std: np.ndarray, device: str = 'cpu'):
        super().__init__()

        self.device = device
        self.config = config
        self.kind = config.head.kind
        self.num_keypoints = config.num_keypoints
        self.noise_samples = config.head.noise_samples

        self.output = build_pose_output(config)
        self.target_dim = self.output.dim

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

        self.unet = ConditionalUNet(self.target_dim, config.head.condition_dim, config.head.hidden_dims)

        self.ddpm = DDPM(config.head.num_timesteps, config.head.clip_x0)

        self.register_buffer('target_mean', torch.as_tensor(target_mean, dtype=torch.float32))
        self.register_buffer('target_std', torch.as_tensor(target_std, dtype=torch.float32))

        self.to(device)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = 'cpu') -> 'PoseDiff':
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        config = checkpoint['config']

        # checkpoints from before the pose outputs store per-axis keypoint statistics
        state, statistics = checkpoint['model'], {}
        for key in ('target_mean', 'target_std'):
            value = np.asarray(checkpoint[key])

            statistics[key] = np.tile(value, config.num_keypoints) if value.shape == (3,) else value
            state[key] = torch.as_tensor(statistics[key], dtype=torch.float32)

        model = cls(config, statistics['target_mean'], statistics['target_std'], device)
        model.load_state_dict(state)

        return model.eval()

    def normalize(self, vectors: torch.Tensor) -> torch.Tensor:
        return (vectors - self.target_mean) / self.target_std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.target_std + self.target_mean

    def features(self, image: torch.Tensor) -> torch.Tensor:
        return self.feature_projection(self.encoder(image))  # batch_size, timestep_dim

    def denoise(self, noisy_keypoints: torch.Tensor, timesteps: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        condition = self.condition_mlp(torch.cat([features, self.timestep_embedder(timesteps)], dim=-1))

        return self.unet(noisy_keypoints, condition)

    def compute_loss(self, image: torch.Tensor, keypoints: torch.Tensor, joint_angles: torch.Tensor) -> torch.Tensor:
        features = self.features(image)
        x0 = self.normalize(self.output.encode(keypoints, joint_angles))  # batch_size, target_dim

        if self.kind == 'regression':
            timesteps = torch.zeros(len(x0), dtype=torch.long, device=x0.device)
            predicted_x0 = self.denoise(torch.zeros_like(x0), timesteps, features)

            loss = F.mse_loss(predicted_x0, x0)
            keypoint_weights = torch.ones(len(x0), device=x0.device)

        else:
            features = features.repeat_interleave(self.noise_samples, dim=0)
            x0 = x0.repeat_interleave(self.noise_samples, dim=0)  # batch_size * noise_samples, target_dim
            keypoints = keypoints.repeat_interleave(self.noise_samples, dim=0)

            timesteps = torch.randint(0, self.ddpm.num_timesteps, (len(x0),), device=x0.device)
            noise = torch.randn_like(x0)
            noisy_x0 = self.ddpm.add_noise(x0, timesteps, noise)

            predicted_noise = self.denoise(noisy_x0, timesteps, features)

            loss = F.mse_loss(predicted_noise, noise)
            predicted_x0 = self.ddpm.predict_x0(noisy_x0, timesteps, predicted_noise)
            # the clean-pose estimate is only meaningful at low noise, so weight it by the signal fraction
            keypoint_weights = self.ddpm.sqrt_alphas_cumprod[timesteps] ** 2

        if self.config.head.keypoint_loss_weight > 0:
            loss = loss + self.config.head.keypoint_loss_weight * self.keypoint_loss(
                predicted_x0,
                keypoints,
                keypoint_weights
            )

        return loss

    def keypoint_loss(self, predicted_x0: torch.Tensor, keypoints: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Squared keypoint error of the predicted pose, in units of head.keypoint_loss_scale"""
        # for a kinematic output this scores each joint by how far it moves the arm, not by its angle
        predicted_keypoints = self.output.decode(self.denormalize(predicted_x0.float()))  # batch_size, num_keypoints, 3

        errors = (
            ((predicted_keypoints - keypoints.float()) / self.config.head.keypoint_loss_scale)
            .pow(2)
            .sum(dim=-1)
            .mean(dim=-1)  # batch_size
        )

        return (weights * errors).mean()

    def sample_vectors(
        self,
        features: torch.Tensor,
        num_samples: int = 1,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Pose vectors in the output's own units"""
        batch_size = len(features)

        if self.kind == 'regression':
            timesteps = torch.zeros(batch_size, dtype=torch.long, device=features.device)
            zeros = torch.zeros(batch_size, self.target_dim, device=features.device)

            return (
                self.denormalize(self.denoise(zeros, timesteps, features))
                .unsqueeze(1)
                .expand(-1, num_samples, -1)  # batch_size, num_samples, target_dim
            )

        features = features.repeat_interleave(num_samples, dim=0)

        x0 = self.ddpm.sample(
            lambda noisy_vectors, timesteps: self.denoise(noisy_vectors, timesteps, features),
            (len(features), self.target_dim),
            features.device,
            generator
        )

        return (
            self.denormalize(x0)
            .view(batch_size, num_samples, self.target_dim)  # batch_size, num_samples, target_dim
        )

    def predict(
        self,
        features: torch.Tensor,
        num_samples: int = 1,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        vectors = self.sample_vectors(features, num_samples, generator)

        return self.output.decode(vectors)  # batch_size, num_samples, num_keypoints, 3
