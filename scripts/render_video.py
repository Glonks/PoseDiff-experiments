import os

# offscreen rendering on the GPU, set before MuJoCo is imported
os.environ.setdefault('MUJOCO_GL', 'egl')

import tyro
import torch
import tempfile
import subprocess
import numpy as np
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import torch.nn.functional as F

from pathlib import Path
from dataclasses import dataclass
from matplotlib.animation import FFMpegWriter

from posediff.models import PoseDiff
from posediff.evaluate import run_inference, wrap_angle
from posediff.datasets import DreamDataset
from posediff.visualization import PandaRenderer, ViewCamera
from posediff.models.components import KinematicOutput
from posediff.datasets.dream_dataset import IMAGENET_MEAN, IMAGENET_STD

# A clip of the true arm against the predicted one on a contiguous stretch of a (real) sequence, one row per view:
#   image:     the network input with the predicted arm drawn over the real one as an orange ghost
#   head-on:   both arms seen orthographically along the camera's axis, as in the image
#   isometric: both arms and the camera seen orthographically from behind its right shoulder; an error in depth
#              alone does not show head-on, which keeps only x and y in metres, and shows here
#   joints:    true and predicted joint angles over the clip
# With compare_captured, a first row shows the image as captured and the second resampled to the training camera.
# The arm needs a kinematic output (joint angles and base pose) and the Panda model from
# scripts/download_panda_model.sh.

TRUTH_COLOR      = '#10223a'
PREDICTION_COLOR = '#ff7a1a'
TEXT_COLOR       = '#3d3d3d'
GRID_COLOR       = '#e4e4e4'

TRUTH_TINT      = (0.30, 0.38, 0.50)
PREDICTION_TINT = (1.00, 0.48, 0.10)

PREDICTION_ALPHA = 0.6   # in front of the true arm or in the image
HIDDEN_ALPHA     = 0.3   # behind the true arm
SAMPLE_ALPHA     = 0.12  # each extra diffusion sample

# direction the isometric view looks along, in the camera frame (x right, y down, z forward):
# from behind, above and to the right of the camera
ISOMETRIC_DIRECTION = np.array([-1.0, 1.0, 1.0]) / np.sqrt(3.0)


@dataclass
class Config:
    checkpoint:       str
    output:           str
    test_set:         str   = 'real/panda-3cam_realsense'
    start_frame:      int   = 0
    num_frames:       int   = 600
    frame_step:       int   = 1
    fps:              int   = 30
    num_samples:      int   = 1  # diffusion samples per frame, the extra ones drawn faintly
    canonical_camera: bool  = True
    compare_captured: bool  = False  # add a row with the image as captured, above the resampled one
    panda_model:      str   = '~/assets/mujoco_menagerie/franka_emika_panda/panda.xml'
    image_scale:      int   = 2  # the network input is small, so the image panel is drawn this many times larger
    panel_size:       int   = 480  # pixels of each 3D panel
    preview_seconds:  float = 10.0  # also write an animated WebP of the first seconds (for READMEs), 0 for none
    preview_fps:      int   = 15
    preview_quality:  int   = 70


@dataclass
class Pose:
    joint_angles: np.ndarray  # ..., 7
    rotation:     np.ndarray  # ..., 3, 3 (base in the camera frame)
    translation:  np.ndarray  # ..., 3


@dataclass
class View:
    title:          str
    dataset:        DreamDataset
    ground_truth:   np.ndarray  # num_frames, num_keypoints, 3
    prediction:     np.ndarray  # num_frames, num_samples, num_keypoints, 3
    true_pose:      Pose        # num_frames, ...
    predicted_pose: Pose        # num_frames, num_samples, ...


def split_pose(output: KinematicOutput, vectors: torch.Tensor) -> Pose:
    joint_angles, rotation, translation = output.split(vectors.float())

    return Pose(
        joint_angles.numpy().astype(np.float64),
        rotation.numpy().astype(np.float64),
        translation.numpy().astype(np.float64)
    )


def build_view(model: PoseDiff, config: Config, canonical_camera: bool) -> View:
    if not isinstance(model.output, KinematicOutput):
        raise ValueError('Drawing the arm needs a model with a kinematic output (head.output=kinematics)')

    model_config = model.config
    data_root = Path(model_config.data.root).expanduser()
    image_size = (model_config.data.image_height, model_config.data.image_width)

    target_intrinsics = (
        DreamDataset(data_root / model_config.data.train_set, model_config.keypoint_names, image_size)
        .intrinsics
        .numpy()
        .astype(np.float64)
        if canonical_camera
        else None
    )
    dataset = DreamDataset(
        data_root / config.test_set,
        model_config.keypoint_names,
        image_size,
        target_intrinsics=target_intrinsics
    )

    last_frame = min(len(dataset), config.start_frame + config.num_frames * config.frame_step)
    dataset.frame_indices = np.arange(config.start_frame, last_frame, config.frame_step)

    results = run_inference(
        model,
        dataset,
        num_workers=model_config.data.num_workers,
        num_samples=config.num_samples
    )

    true_vectors = model.output.encode(
        torch.as_tensor(results['ground_truth']).float(),
        torch.as_tensor(results['joint_angles']).float()
    )  # num_frames, target_dim

    return View(
        'resampled to the training camera' if canonical_camera else 'as captured',
        dataset,
        results['ground_truth'],
        results['prediction'],
        split_pose(model.output, true_vectors),
        split_pose(model.output, torch.as_tensor(results['vectors']))
    )


def network_image(dataset: DreamDataset, item: int, scale: int) -> np.ndarray:
    image = dataset[item]['image']  # 3, height, width

    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]

    return (
        F.interpolate((image * std + mean)[None], scale_factor=scale, mode='bilinear', align_corners=False)[0]
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy()
    )  # height * scale, width * scale, 3


def image_camera(view: View, scale: int) -> ViewCamera:
    intrinsics = view.dataset.intrinsics.numpy().astype(np.float64)
    height, width = view.dataset.image_size

    # pixel centres stay put when the image is scaled
    return ViewCamera(
        np.eye(3),
        np.zeros(3),
        width * scale,
        height * scale,
        intrinsics=np.array([
            intrinsics[0, 0] * scale,
            intrinsics[1, 1] * scale,
            (intrinsics[0, 2] + 0.5) * scale - 0.5,
            (intrinsics[1, 2] + 0.5) * scale - 0.5,
        ])
    )


def look_along(direction: np.ndarray) -> np.ndarray:
    """View axes (x right, y down, z forward) looking along direction, the camera's down kept down"""
    forward = direction / np.linalg.norm(direction)

    down = np.array([0.0, 1.0, 0.0])
    down = down - down @ forward * forward
    down /= np.linalg.norm(down)

    return np.stack([np.cross(down, forward), down, forward], axis=1)  # columns are the view axes


def framed_camera(
    arm_points: np.ndarray,
    fixed_points: np.ndarray,
    rotation: np.ndarray,
    size: int,
    padding: float = 0.15
) -> ViewCamera:
    """Square orthographic view along the rotation's z axis that fits the arm (num_points, 3; up to outliers),
    the fixed points (the camera) and the arm's own thickness"""
    arm_local = arm_points @ rotation  # num_points, 3
    fixed_local = fixed_points @ rotation  # num_fixed, 3

    low = np.minimum(np.percentile(arm_local, 1, axis=0), fixed_local.min(axis=0)) - padding
    high = np.maximum(np.percentile(arm_local, 99, axis=0), fixed_local.max(axis=0)) + padding
    center = (low + high) / 2

    extent = max(high[0] - low[0], high[1] - low[1])

    # far enough back that nothing is behind the view
    position = rotation @ np.array([center[0], center[1], low[2] - 1.0])

    return ViewCamera(rotation, position, size, size, ortho_height=extent)


def space_cameras(view: View, size: int) -> list[tuple[str, ViewCamera]]:
    arm_points = np.concatenate([
        view.ground_truth.reshape(-1, 3),
        view.prediction[:, 0].reshape(-1, 3),
    ])
    frustum = camera_frustum(view.dataset.intrinsics.numpy().astype(np.float64), view.dataset.image_size)

    return [
        ('head-on, as the camera sees it', framed_camera(arm_points, frustum, np.eye(3), size)),
        ('isometric', framed_camera(arm_points, frustum, look_along(ISOMETRIC_DIRECTION), size)),
    ]


def camera_frustum(intrinsics: np.ndarray, image_size: tuple[int, int], depth: float = 0.25) -> np.ndarray:
    """Line strip of the camera's viewing pyramid in its own frame"""
    height, width = image_size
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)

    rays = np.concatenate([
        (corners - intrinsics[:2, 2]) / intrinsics[[0, 1], [0, 1]],
        np.ones((4, 1)),
    ], axis=1) * depth  # 4, 3

    apex = np.zeros(3)

    return np.array([apex, rays[0], rays[1], apex, rays[2], rays[3], apex, rays[0], rays[3], rays[2], rays[1]])


def blend(canvas: np.ndarray, rgb: np.ndarray, mask: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    alpha = np.broadcast_to(alpha, mask.shape) * mask  # height, width

    return canvas * (1 - alpha[..., None]) + rgb / 255 * alpha[..., None]


class FrameComposer:
    """The image and 3D panels of one frame, from renders of the true and predicted arms"""

    def __init__(self, model_path: str):
        self.truth = PandaRenderer(model_path, color=TRUTH_TINT)
        self.prediction = PandaRenderer(model_path, color=PREDICTION_TINT)

    def predicted_renders(self, view: View, frame_index: int, camera: ViewCamera) -> list:
        pose = view.predicted_pose

        return [
            self.prediction.render(
                pose.joint_angles[frame_index, sample_index],
                pose.rotation[frame_index, sample_index],
                pose.translation[frame_index, sample_index],
                camera
            )
            for sample_index
            in range(pose.joint_angles.shape[1])
        ]

    def image_panel(self, view: View, frame_index: int, camera: ViewCamera, image: np.ndarray) -> np.ndarray:
        renders = self.predicted_renders(view, frame_index, camera)

        canvas = image
        for rgb, depth in renders[1:]:
            canvas = blend(canvas, rgb, np.isfinite(depth), SAMPLE_ALPHA)

        rgb, depth = renders[0]

        return blend(canvas, rgb, np.isfinite(depth), PREDICTION_ALPHA)

    def space_panel(self, view: View, frame_index: int, camera: ViewCamera) -> np.ndarray:
        true_rgb, true_depth = self.truth.render(
            view.true_pose.joint_angles[frame_index],
            view.true_pose.rotation[frame_index],
            view.true_pose.translation[frame_index],
            camera
        )
        renders = self.predicted_renders(view, frame_index, camera)

        canvas = np.ones((camera.height, camera.width, 3))
        canvas = blend(canvas, true_rgb, np.isfinite(true_depth), 1.0)

        for rgb, depth in renders[1:]:
            canvas = blend(canvas, rgb, np.isfinite(depth), SAMPLE_ALPHA)

        # the predicted arm shows through the true one where it is behind it
        rgb, depth = renders[0]
        alpha = np.where(depth <= true_depth, PREDICTION_ALPHA, HIDDEN_ALPHA)

        return blend(canvas, rgb, np.isfinite(depth), alpha)


def style_axes(axes: plt.Axes):
    for spine in axes.spines.values():
        spine.set_color(GRID_COLOR)

    axes.tick_params(colors=TEXT_COLOR, labelsize=8)


def add_joint_panels(figure: plt.Figure, cell, view: View, fps: int) -> list:
    """Seven traces of true and predicted joint angles with a cursor each; returns the cursors"""
    joint_grid = cell.subgridspec(7, 1, hspace=0.15)
    frame_axis = np.arange(len(view.ground_truth)) / fps

    true_angles = view.true_pose.joint_angles  # num_frames, 7
    true_degrees = np.degrees(true_angles)

    # a full turn apart is the same arm, so predictions are drawn within half a turn of the truth
    predicted_degrees = true_degrees + np.degrees(
        wrap_angle(view.predicted_pose.joint_angles[:, 0] - true_angles)
    )  # num_frames, 7

    # one span in degrees for every joint, so the size of a gap means the same in each panel
    both_degrees = np.stack([true_degrees, predicted_degrees])  # 2, num_frames, 7
    centers = (both_degrees.max(axis=(0, 1)) + both_degrees.min(axis=(0, 1))) / 2  # 7
    half_span = max(20.0, (both_degrees.max(axis=(0, 1)) - both_degrees.min(axis=(0, 1))).max() / 2 + 5)

    cursors = []
    for joint_index in range(7):
        joint_axes = figure.add_subplot(joint_grid[joint_index])
        style_axes(joint_axes)

        joint_axes.plot(frame_axis, true_degrees[:, joint_index], color=TRUTH_COLOR, linewidth=1.5)
        joint_axes.plot(frame_axis, predicted_degrees[:, joint_index], color=PREDICTION_COLOR, linewidth=1.2)
        joint_axes.set_ylim(centers[joint_index] - half_span, centers[joint_index] + half_span)
        joint_axes.set_ylabel(f'j{joint_index + 1}', fontsize=8, color=TEXT_COLOR, rotation=0, labelpad=12)
        joint_axes.tick_params(labelbottom=joint_index == 6)

        if joint_index == 0:
            joint_axes.set_title('joint angles (deg), true and predicted', fontsize=10, color=TEXT_COLOR)
        if joint_index == 6:
            joint_axes.set_xlabel('seconds', fontsize=8, color=TEXT_COLOR)

        cursors.append(joint_axes.axvline(0, color=TEXT_COLOR, linewidth=0.8, alpha=0.6))

    return cursors


def write_preview(video_path: Path, seconds: float, fps: int, quality: int):
    # animated WebP keeps the full resolution and colours where a GIF of the same size cannot; needs img2webp (libwebp)
    with tempfile.TemporaryDirectory() as frames_dir:
        subprocess.run(
            [
                'ffmpeg', '-y', '-loglevel', 'error',
                '-t', str(seconds),
                '-i', str(video_path),
                '-vf', f'fps={fps}',
                f'{frames_dir}/%04d.png',
            ],
            check=True
        )

        frame_paths = sorted(str(path) for path in Path(frames_dir).glob('*.png'))
        subprocess.run(
            [
                'img2webp', '-loop', '0', '-lossy', '-q', str(quality), '-m', '4', '-d', str(round(1000 / fps)),
                *frame_paths,
                '-o', str(video_path.with_suffix('.webp')),
            ],
            check=True
        )


def main(config: Config):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = PoseDiff.from_checkpoint(config.checkpoint, device).to(memory_format=torch.channels_last)

    views = [build_view(model, config, False)] if config.compare_captured else []
    views.append(build_view(model, config, config.canonical_camera))

    composer = FrameComposer(str(Path(config.panda_model).expanduser()))
    num_frames = len(views[-1].ground_truth)
    num_rows = len(views)

    figure = plt.figure(figsize=(16.0, 4.0 * num_rows if num_rows > 1 else 4.4), dpi=100)
    grid = figure.add_gridspec(
        num_rows,
        4,
        width_ratios=[1.3, 1.0, 1.0, 1.0],
        left=0.01,
        right=0.985,
        top=0.93,
        bottom=0.08,
        wspace=0.12,
        hspace=0.2
    )

    rows = []
    for row_index, view in enumerate(views):
        image_axes = figure.add_subplot(grid[row_index, 0])
        image_axes.set_axis_off()
        image_axes.set_title(view.title, fontsize=10, color=TEXT_COLOR)

        camera = image_camera(view, config.image_scale)
        image_artist = image_axes.imshow(np.ones((camera.height, camera.width, 3)))

        # the camera's pyramid is fixed in the camera frame, so it is drawn once per 3D panel
        frustum = camera_frustum(view.dataset.intrinsics.numpy().astype(np.float64), view.dataset.image_size)

        spaces = []
        for column, (title, space_camera) in enumerate(space_cameras(view, config.panel_size), start=1):
            space_axes = figure.add_subplot(grid[row_index, column])
            space_axes.set_axis_off()
            space_axes.set_title(title, fontsize=10, color=TEXT_COLOR)

            space_artist = space_axes.imshow(np.ones((space_camera.height, space_camera.width, 3)))

            frustum_pixels = space_camera.project(frustum)  # 11, 2
            space_axes.plot(frustum_pixels[:, 0], frustum_pixels[:, 1], color=TEXT_COLOR, linewidth=0.8)
            space_axes.set_xlim(0, space_camera.width)
            space_axes.set_ylim(space_camera.height, 0)

            spaces.append((space_camera, space_artist))

        rows.append((view, camera, image_artist, spaces))

    cursors = add_joint_panels(figure, grid[:, 3], views[-1], config.fps)

    # a legend for the arms, once
    figure.text(0.01, 0.015, 'true arm', color=TRUTH_COLOR, fontsize=10, fontweight='bold')
    figure.text(0.07, 0.015, 'predicted arm', color=PREDICTION_COLOR, fontsize=10, fontweight='bold')

    def draw_frame(frame_index: int):
        for view, camera, image_artist, spaces in rows:
            image = network_image(view.dataset, frame_index, config.image_scale)
            image_artist.set_data(composer.image_panel(view, frame_index, camera, image))

            for space_camera, space_artist in spaces:
                space_artist.set_data(composer.space_panel(view, frame_index, space_camera))

        for cursor in cursors:
            cursor.set_xdata([frame_index / config.fps])

    output_path = Path(config.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = FFMpegWriter(fps=config.fps, codec='libx264', extra_args=['-pix_fmt', 'yuv420p', '-crf', '23'])
    with writer.saving(figure, str(output_path), dpi=100):
        for frame_index in range(num_frames):
            draw_frame(frame_index)
            writer.grab_frame()

    print(f'Wrote {output_path} ({num_frames} frames)')

    if config.preview_seconds > 0:
        write_preview(output_path, config.preview_seconds, config.preview_fps, config.preview_quality)
        print(f'Wrote {output_path.with_suffix(".webp")}')


if __name__ == '__main__':
    config = tyro.cli(Config)

    main(config)
