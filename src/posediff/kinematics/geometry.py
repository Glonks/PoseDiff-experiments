import torch
import torch.nn.functional as F


def rigid_alignment(source: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotation and translation with rotation @ source + translation closest to target (Kabsch)"""
    source_mean = source.mean(dim=1, keepdim=True)
    target_mean = target.mean(dim=1, keepdim=True)

    covariance = (target - target_mean).transpose(1, 2) @ (source - source_mean)  # batch_size, 3, 3
    left, _, right_transposed = torch.linalg.svd(covariance)

    # flip the last axis where the best orthogonal fit is a reflection
    signs = torch.ones_like(source_mean.squeeze(1))
    signs[:, -1] = torch.linalg.det(left @ right_transposed).sign()

    rotation = left @ torch.diag_embed(signs) @ right_transposed
    translation = target_mean.squeeze(1) - (rotation @ source_mean.transpose(1, 2)).squeeze(-1)

    return rotation, translation  # batch_size, 3, 3 and batch_size, 3


def rotation_to_6d(rotation: torch.Tensor) -> torch.Tensor:
    """First two columns, the continuous rotation representation of Zhou et al. (2019)"""
    return (
        rotation[..., :, :2]
        .transpose(-1, -2)
        .flatten(-2)  # ..., 6
    )


def rotation_from_6d(representation: torch.Tensor) -> torch.Tensor:
    first, second = representation.unflatten(-1, (2, 3)).unbind(-2)

    first = F.normalize(first, dim=-1)
    second = F.normalize(second - (first * second).sum(dim=-1, keepdim=True) * first, dim=-1)
    third = torch.cross(first, second, dim=-1)

    return torch.stack([first, second, third], dim=-1)  # ..., 3, 3


def rotation_angle(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Angle of first^T second, in radians"""
    cosine = ((first.transpose(-1, -2) @ second).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2

    return cosine.clamp(-1, 1).arccos()
