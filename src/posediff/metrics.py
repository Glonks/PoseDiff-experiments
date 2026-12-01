import numpy as np

# All functions take metres: prediction and ground_truth are num_frames, num_keypoints, 3 camera-frame
# keypoints, and intrinsics is the 3, 3 matrix of the image the network saw


AUC_MAX_THRESHOLD = 0.1  # DREAM / PoseDiff AUC range: 0 to 100 mm


def project(points: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    homogeneous = np.einsum('ij,...kj->...ki', intrinsics, points)  # ..., num_keypoints, 3

    return homogeneous[..., :2] / np.clip(homogeneous[..., 2:3], 1e-6, None)


def average_distance(prediction: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    return (
        np.linalg.norm(prediction - ground_truth, axis=-1)
        .mean(axis=-1)  # num_frames
    )


def area_under_curve(distances: np.ndarray, max_threshold: float = AUC_MAX_THRESHOLD, num_steps: int = 1000) -> float:
    thresholds = np.linspace(0, max_threshold, num_steps)

    accuracies = (distances[None, :] < thresholds[:, None]).mean(axis=1)

    return float(np.trapezoid(accuracies, thresholds) / max_threshold)


def ray_decomposition(prediction: np.ndarray, ground_truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Error along the camera ray through the ground truth point (signed depth error) and across it"""
    rays = ground_truth / np.linalg.norm(ground_truth, axis=-1, keepdims=True)
    errors = prediction - ground_truth

    depth_errors = (errors * rays).sum(axis=-1)
    lateral_errors = np.linalg.norm(errors - depth_errors[..., None] * rays, axis=-1)

    return depth_errors, lateral_errors


def optimal_ray_scale(prediction: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    """Per-frame scale s minimizing ||s * prediction - ground_truth||"""
    # scaling about the camera centre leaves every projection unchanged, so this isolates the
    # perspective ambiguity: a skeleton that is right in the image but at the wrong distance or size
    return (
        (prediction * ground_truth).sum(axis=(-1, -2)) /
        np.clip((prediction * prediction).sum(axis=(-1, -2)), 1e-12, None)
    )


def bone_lengths(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.diff(points, axis=-2), axis=-1)  # num_frames, num_keypoints - 1


def evaluate(prediction: np.ndarray, ground_truth: np.ndarray, intrinsics: np.ndarray) -> dict[str, float]:
    millimetres = 1000.0

    distances = average_distance(prediction, ground_truth)
    absolute_axis_errors = np.abs(prediction - ground_truth).mean(axis=(0, 1))

    depth_errors, lateral_errors = ray_decomposition(prediction, ground_truth)

    reprojection_errors = np.linalg.norm(
        project(prediction, intrinsics) - project(ground_truth, intrinsics),
        axis=-1
    )

    scales = optimal_ray_scale(prediction, ground_truth)
    scaled_distances = average_distance(scales[:, None, None] * prediction, ground_truth)

    bone_errors = np.abs(bone_lengths(prediction) - bone_lengths(ground_truth))

    # mean keypoint depth of prediction over ground truth, a global depth bias shows up here
    depth_ratios = prediction[..., 2].mean(axis=-1) / ground_truth[..., 2].mean(axis=-1)

    return {
        'num_frames':             int(len(distances)),
        'add_mean_mm':            float(distances.mean() * millimetres),
        'add_median_mm':          float(np.median(distances) * millimetres),
        'auc_100mm':              area_under_curve(distances),
        'absolute_x_mm':          float(absolute_axis_errors[0] * millimetres),
        'absolute_y_mm':          float(absolute_axis_errors[1] * millimetres),
        'absolute_z_mm':          float(absolute_axis_errors[2] * millimetres),
        'depth_median_mm':        float(np.median(np.abs(depth_errors)) * millimetres),
        'depth_bias_mm':          float(depth_errors.mean() * millimetres),
        'lateral_median_mm':      float(np.median(lateral_errors) * millimetres),
        'reprojection_median_px': float(np.median(reprojection_errors)),
        'optimal_scale_median':   float(np.median(scales)),
        'add_after_scale_mm':     float(scaled_distances.mean() * millimetres),
        'bone_error_mm':          float(bone_errors.mean() * millimetres),
        'depth_ratio_median':     float(np.median(depth_ratios)),
    }


def rigid_pnp_depth_floor(
    ground_truth: np.ndarray,
    intrinsics: np.ndarray,
    pixel_sigma: float = 1.0,
    num_trials: int = 20,
    seed: int = 0
) -> dict[str, float]:
    """Depth and lateral error of PnP with the exact 3D shape known and noisy 2D keypoints"""
    # an optimistic bound for a network, which must also infer the joint configuration
    import cv2

    generator = np.random.default_rng(seed)
    intrinsics = intrinsics.astype(np.float64)

    depth_errors, lateral_errors = [], []
    for points in ground_truth:
        pixels = project(points[None], intrinsics)[0]

        for _ in range(num_trials):
            noisy_pixels = pixels + generator.normal(0, pixel_sigma, pixels.shape)

            success, rotation_vector, translation = cv2.solvePnP(
                points,
                noisy_pixels,
                intrinsics,
                None,
                flags=cv2.SOLVEPNP_EPNP
            )
            if not success:
                continue

            _, rotation_vector, translation = cv2.solvePnP(
                points,
                noisy_pixels,
                intrinsics,
                None,
                rotation_vector,
                translation,
                True,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            R, _ = cv2.Rodrigues(rotation_vector)
            estimate = points @ R.T + translation.reshape(1, 3)

            depth_error, lateral_error = ray_decomposition(estimate[None], points[None])

            depth_errors.append(np.abs(depth_error))
            lateral_errors.append(lateral_error)

    # medians, because a few near-degenerate frames make PnP diverge and would dominate a mean
    depth_median = np.median(np.concatenate(depth_errors, axis=None))
    lateral_median = np.median(np.concatenate(lateral_errors, axis=None))

    return {
        'pixel_sigma':        pixel_sigma,
        'depth_median_mm':    float(depth_median * 1000),
        'lateral_median_mm':  float(lateral_median * 1000),
        'depth_over_lateral': float(depth_median / lateral_median),
    }
