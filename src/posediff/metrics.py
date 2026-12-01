"""Evaluation metrics, including the decompositions used to diagnose depth (Z) error.

All inputs are numpy arrays in metres: pred and gt are (N, K, 3) camera-frame keypoints, and
K_cam is a (3, 3) or (N, 3, 3) intrinsics matrix for the image the network saw.
"""
from __future__ import annotations

import numpy as np

AUC_MAX_M = 0.1  # DREAM / PoseDiff AUC threshold range: 0-100 mm


def project(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    K = np.broadcast_to(K, points.shape[:-2] + (3, 3)) if K.ndim == 2 else K
    uvw = np.einsum("...ij,...kj->...ki", K, points)
    return uvw[..., :2] / np.clip(uvw[..., 2:3], 1e-6, None)


def add_per_sample(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.linalg.norm(pred - gt, axis=-1).mean(-1)


def auc(add: np.ndarray, max_threshold: float = AUC_MAX_M, steps: int = 1000) -> float:
    thresholds = np.linspace(0, max_threshold, steps)
    acc = (add[None, :] < thresholds[:, None]).mean(1)
    return float(np.trapezoid(acc, thresholds) / max_threshold)


def ray_decomposition(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the 3D error at each keypoint into the component along the camera ray through the
    ground truth point (depth error, signed) and the component perpendicular to it (lateral)."""
    ray = gt / np.linalg.norm(gt, axis=-1, keepdims=True)
    err = pred - gt
    along = (err * ray).sum(-1)
    lateral = np.linalg.norm(err - along[..., None] * ray, axis=-1)
    return along, lateral


def optimal_ray_scale(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-sample scalar s minimizing ||s * pred - gt||. Scaling every point about the camera
    centre leaves its 2D projection unchanged, so this isolates the perspective size/distance
    ambiguity: a skeleton that is right in the image but at the wrong distance (or wrong size)."""
    return (pred * gt).sum((-1, -2)) / np.clip((pred * pred).sum((-1, -2)), 1e-12, None)


def bone_lengths(points: np.ndarray) -> np.ndarray:
    """Distances between consecutive keypoints along the kinematic chain, (N, K-1)."""
    return np.linalg.norm(np.diff(points, axis=-2), axis=-1)


def evaluate(pred: np.ndarray, gt: np.ndarray, K_cam: np.ndarray) -> dict[str, float]:
    mm = 1000.0
    add = add_per_sample(pred, gt)
    abs_axis = np.abs(pred - gt).mean((0, 1))
    along, lateral = ray_decomposition(pred, gt)
    reproj = np.linalg.norm(project(pred, K_cam) - project(gt, K_cam), axis=-1)
    s = optimal_ray_scale(pred, gt)
    add_scaled = add_per_sample(s[:, None, None] * pred, gt)
    bone_err = np.abs(bone_lengths(pred) - bone_lengths(gt))
    # Mean predicted keypoint depth vs ground truth: a global bias shows up here.
    depth_ratio = pred[..., 2].mean(-1) / gt[..., 2].mean(-1)

    return {
        "n": int(len(add)),
        "add_mean_mm": float(add.mean() * mm),
        "add_median_mm": float(np.median(add) * mm),
        "auc_100mm": auc(add),
        "abs_x_mm": float(abs_axis[0] * mm),
        "abs_y_mm": float(abs_axis[1] * mm),
        "abs_z_mm": float(abs_axis[2] * mm),
        "ray_depth_abs_mm": float(np.abs(along).mean() * mm),
        "ray_depth_bias_mm": float(along.mean() * mm),
        "ray_lateral_mm": float(lateral.mean() * mm),
        "reproj_px": float(reproj.mean()),
        "scale_opt_median": float(np.median(s)),
        "scale_opt_abs_dev": float(np.abs(s - 1).mean()),
        "add_after_scale_mm": float(add_scaled.mean() * mm),
        "bone_err_mm": float(bone_err.mean() * mm),
        "depth_ratio_median": float(np.median(depth_ratio)),
    }


def rigid_pnp_depth_amplification(gt: np.ndarray, K_cam: np.ndarray, pixel_sigma: float = 1.0,
                                  trials: int = 20, seed: int = 0) -> dict[str, float]:
    """Geometric floor: if the robot's exact 3D shape were known (a rigid body with known
    keypoints) and only 2D detections were noisy, how large would depth error be relative to
    lateral error? Answered by Monte-Carlo PnP on each frame. This is an optimistic bound for a
    network, which must also infer the joint configuration."""
    import cv2

    rng = np.random.default_rng(seed)
    K = K_cam.astype(np.float64)
    along_all, lateral_all = [], []
    for pts in gt:
        uv = project(pts[None], K)[0]
        for _ in range(trials):
            noisy = uv + rng.normal(0, pixel_sigma, uv.shape)
            ok, rvec, tvec = cv2.solvePnP(pts, noisy, K, None, flags=cv2.SOLVEPNP_EPNP)
            if not ok:
                continue
            ok, rvec, tvec = cv2.solvePnP(pts, noisy, K, None, rvec, tvec, True,
                                          flags=cv2.SOLVEPNP_ITERATIVE)
            R, _ = cv2.Rodrigues(rvec)
            est = pts @ R.T + tvec.reshape(1, 3)
            a, l = ray_decomposition(est[None], pts[None])
            along_all.append(np.abs(a)); lateral_all.append(l)
    # Medians: a few near-degenerate frames make PnP diverge and would dominate a mean.
    along = np.concatenate(along_all, axis=None)
    lateral = np.concatenate(lateral_all, axis=None)
    return {
        "pixel_sigma": pixel_sigma,
        "depth_abs_median_mm": float(np.median(along) * 1000),
        "lateral_median_mm": float(np.median(lateral) * 1000),
        "depth_over_lateral": float(np.median(along) / np.median(lateral)),
    }
