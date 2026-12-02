import math
import torch
import torch.nn as nn


# Franka Emika Panda, modified (Craig) DH parameters from the Franka documentation, one row per frame:
# a (of the previous frame, metres), d (metres), alpha (of the previous frame, radians), revolute
# franka_description uses these frames as its link frames, so DREAM's keypoints are their origins
PANDA_DH = [
    (0.0,     0.333, 0.0,          True),   # panda_link1
    (0.0,     0.0,   -math.pi / 2, True),   # panda_link2
    (0.0,     0.316, math.pi / 2,  True),   # panda_link3
    (0.0825,  0.0,   math.pi / 2,  True),   # panda_link4
    (-0.0825, 0.384, -math.pi / 2, True),   # panda_link5
    (0.0,     0.0,   math.pi / 2,  True),   # panda_link6
    (0.088,   0.0,   math.pi / 2,  True),   # panda_link7
    (0.0,     0.107, 0.0,          False),  # panda_link8 (flange); panda_hand shares its origin
]

FRAME_NAMES = [
    'panda_link0',
    'panda_link1',
    'panda_link2',
    'panda_link3',
    'panda_link4',
    'panda_link5',
    'panda_link6',
    'panda_link7',
    'panda_hand',
]

NUM_JOINTS = 7


def dh_transform(a: float, d: float, alpha: float, theta: torch.Tensor) -> torch.Tensor:
    """RotX(alpha) TransX(a) RotZ(theta) TransZ(d) for a batch of angles"""
    cos_theta, sin_theta = theta.cos(), theta.sin()
    cos_alpha, sin_alpha = math.cos(alpha), math.sin(alpha)
    zeros, ones = torch.zeros_like(theta), torch.ones_like(theta)

    rows = [
        [cos_theta, -sin_theta, zeros, zeros + a],
        [sin_theta * cos_alpha, cos_theta * cos_alpha, zeros - sin_alpha, zeros - sin_alpha * d],
        [sin_theta * sin_alpha, cos_theta * sin_alpha, zeros + cos_alpha, zeros + cos_alpha * d],
        [zeros, zeros, zeros, ones],
    ]

    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)  # batch_size, 4, 4


class PandaKinematics(nn.Module):
    """Forward kinematics of the Panda arm: joint angles to keypoint positions in the base frame"""

    def __init__(self, keypoint_names: list[str]):
        super().__init__()

        unknown_names = set(keypoint_names) - set(FRAME_NAMES)
        if unknown_names:
            raise ValueError(f'No Panda frame for keypoints {sorted(unknown_names)}')

        self.frame_indices = [FRAME_NAMES.index(name) for name in keypoint_names]

    def forward(self, joint_angles: torch.Tensor) -> torch.Tensor:
        transform = (
            torch.eye(4, dtype=joint_angles.dtype, device=joint_angles.device)
            .expand(len(joint_angles), 4, 4)  # batch_size, 4, 4
        )
        origins = [transform[:, :3, 3]]

        for index, (a, d, alpha, revolute) in enumerate(PANDA_DH):
            theta = joint_angles[:, index] if revolute else torch.zeros_like(joint_angles[:, 0])
            transform = transform @ dh_transform(a, d, alpha, theta)

            origins.append(transform[:, :3, 3])

        return torch.stack(origins, dim=1)[:, self.frame_indices]  # batch_size, num_keypoints, 3
