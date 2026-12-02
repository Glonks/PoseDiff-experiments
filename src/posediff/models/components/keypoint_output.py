import torch
import numpy as np
import torch.nn as nn


class KeypointOutput(nn.Module):
    """The head predicts camera-frame keypoints directly, 3 free coordinates each (the paper)"""

    def __init__(self, num_keypoints: int):
        super().__init__()

        self.num_keypoints = num_keypoints
        self.dim = 3 * num_keypoints

    def encode(self, keypoints: torch.Tensor, joint_angles: torch.Tensor) -> torch.Tensor:
        return keypoints.flatten(-2)  # batch_size, dim

    def decode(self, vectors: torch.Tensor) -> torch.Tensor:
        return vectors.unflatten(-1, (self.num_keypoints, 3))  # ..., num_keypoints, 3

    def statistics(self, keypoints: np.ndarray, joint_angles: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
        points = keypoints.reshape(-1, 3)
        mean, std = points.mean(axis=0), points.std(axis=0)

        # isotropic: one shared std, so a metre weighs the same on every axis
        if mode == 'isotropic':
            std = np.full(3, np.sqrt((std ** 2).mean()))

        return np.tile(mean, self.num_keypoints), np.tile(std, self.num_keypoints)
