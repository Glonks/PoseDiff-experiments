import torch
import numpy as np
import torch.nn as nn

from ...kinematics import PandaKinematics, NUM_JOINTS, rigid_alignment, rotation_to_6d, rotation_from_6d


class KinematicOutput(nn.Module):
    """The head predicts joint angles and the base pose in the camera frame; keypoints follow by forward kinematics"""
    # vector layout: joint angles (7), base rotation as its first two columns (6), base translation (3, metres)

    def __init__(self, keypoint_names: list[str]):
        super().__init__()

        self.kinematics = PandaKinematics(keypoint_names)
        self.dim = NUM_JOINTS + 6 + 3

    def encode(self, keypoints: torch.Tensor, joint_angles: torch.Tensor) -> torch.Tensor:
        with torch.autocast(keypoints.device.type, enabled=False):
            keypoints, joint_angles = keypoints.float(), joint_angles.float()

            # the ground-truth base pose is the rigid fit of the arm in its own frame onto the camera-frame keypoints
            rotation, translation = rigid_alignment(self.kinematics(joint_angles), keypoints)

        return torch.cat([joint_angles, rotation_to_6d(rotation), translation], dim=-1)  # batch_size, dim

    def split(self, vectors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        joint_angles, rotation_6d, translation = vectors.split([NUM_JOINTS, 6, 3], dim=-1)

        return joint_angles, rotation_from_6d(rotation_6d), translation

    def decode(self, vectors: torch.Tensor) -> torch.Tensor:
        leading_shape = vectors.shape[:-1]
        joint_angles, rotation, translation = self.split(vectors.flatten(0, -2).float())

        keypoints = (
            self.kinematics(joint_angles) @ rotation.transpose(1, 2) +
            translation[:, None]  # batch_size, num_keypoints, 3
        )

        return keypoints.unflatten(0, leading_shape)  # ..., num_keypoints, 3

    def statistics(self, keypoints: np.ndarray, joint_angles: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
        vectors = (
            self.encode(torch.as_tensor(keypoints), torch.as_tensor(joint_angles))
            .double()
            .numpy()  # num_frames, dim
        )

        # per dimension: angles, rotation entries and metres have unrelated scales
        return vectors.mean(axis=0), vectors.std(axis=0) + 1e-6
