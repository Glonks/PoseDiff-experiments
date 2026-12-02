import tyro
import torch
import subprocess
import numpy as np
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from pathlib import Path
from dataclasses import dataclass
from matplotlib.ticker import MaxNLocator
from matplotlib.animation import FFMpegWriter

from posediff.models import PoseDiff
from posediff.metrics import project
from posediff.evaluate import run_inference, wrap_angle
from posediff.datasets import DreamDataset
from posediff.models.components import KinematicOutput
from posediff.datasets.dream_dataset import IMAGENET_MEAN, IMAGENET_STD

# A clip of ground truth against prediction on a contiguous stretch of a (real) sequence, one row per view:
#   image:    the network input with the true skeleton (white) and the predicted one (orange) drawn on it
#   3D:       the same skeletons and the camera in 3D, orthographic, head-on and isometric side by side;
#             a depth error hides in the image, because a skeleton slid along the camera rays projects
#             to the same pixels
#   joints:   true and predicted joint angles over the clip, for a kinematic output
# With compare_captured, a first row shows the image as captured and the second resampled to the training camera.

TRUTH_COLOR      = '#10223a'
PREDICTION_COLOR = '#ff7a1a'
OVERLAY_TRUTH    = '#ffffff'

# title, elevation, azimuth and zoom of the 3D panels: from behind the camera, then isometric from behind its
# right shoulder; head-on, the depth axis points at the viewer and takes no room, so that panel zooms in
SPACE_VIEWS = [
    ('head-on, as the camera sees it', 0.0,   -90.0, 1.7),
    ('isometric',                      35.26, -45.0, 1.1),
]
GRID_COLOR       = '#e4e4e4'
TEXT_COLOR       = '#3d3d3d'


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
    gif_seconds:      float = 10.0  # also write a GIF of the first seconds, 0 for none
    gif_width:        int   = 720


@dataclass
class View:
    title:            str
    dataset:          DreamDataset
    prediction:       np.ndarray         # num_frames, num_samples, num_keypoints, 3
    ground_truth:     np.ndarray         # num_frames, num_keypoints, 3
    joint_angles:     np.ndarray         # num_frames, 7
    predicted_angles: np.ndarray | None  # num_frames, num_samples, 7


def build_view(model: PoseDiff, config: Config, canonical_camera: bool) -> View:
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

    predicted_angles = (
        results['vectors'][..., :7]
        if isinstance(model.output, KinematicOutput)
        else None
    )

    return View(
        'resampled to the training camera' if canonical_camera else 'as captured',
        dataset,
        results['prediction'],
        results['ground_truth'],
        results['joint_angles'],
        predicted_angles
    )


def network_image(dataset: DreamDataset, item: int) -> np.ndarray:
    image = dataset[item]['image']  # 3, height, width

    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]

    return (
        (image * std + mean)
        .clamp(0, 1)
        .permute(1, 2, 0)
        .numpy()
    )


def to_plot_frame(points: np.ndarray) -> np.ndarray:
    """Camera frame (x right, y down, z forward) to plot axes (x right, depth, up)"""
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


def plot_limits(view: View) -> tuple[np.ndarray, np.ndarray]:
    points = to_plot_frame(
        np.concatenate([view.ground_truth, view.prediction[:, 0]])  # 2 * num_frames, num_keypoints, 3
        .reshape(-1, 3)
    )

    low = np.percentile(points, 1, axis=0) - 0.1
    high = np.percentile(points, 99, axis=0) + 0.1
    low[1] = 0.0  # keep the camera in view

    return low, high


def camera_frustum(intrinsics: np.ndarray, image_size: tuple[int, int], depth: float = 0.25) -> np.ndarray:
    """Line strip of the camera's viewing pyramid in plot axes"""
    height, width = image_size
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)

    rays = np.concatenate([
        (corners - intrinsics[:2, 2]) / intrinsics[[0, 1], [0, 1]],
        np.ones((4, 1)),
    ], axis=1) * depth  # 4, 3

    apex = np.zeros(3)
    strip = [apex, rays[0], rays[1], apex, rays[2], rays[3], apex, rays[0], rays[3], rays[2], rays[1]]

    return to_plot_frame(np.array(strip))


def add_space_axes(
    figure: plt.Figure,
    cell,
    view: View,
    title: str,
    elevation: float,
    azimuth: float,
    zoom: float,
    num_samples: int
) -> dict:
    """An orthographic 3D panel with the camera's pyramid and empty skeleton lines to fill per frame"""
    space_axes = figure.add_subplot(cell, projection='3d', proj_type='ortho')
    space_axes.view_init(elev=elevation, azim=azimuth)

    low, high = plot_limits(view)
    space_axes.set_xlim(low[0], high[0])
    space_axes.set_ylim(low[1], high[1])
    space_axes.set_zlim(low[2], high[2])
    space_axes.set_box_aspect(high - low, zoom=zoom)

    space_axes.set_xlabel('x (m)', fontsize=8, color=TEXT_COLOR)
    space_axes.set_ylabel('depth (m)', fontsize=8, color=TEXT_COLOR)
    space_axes.set_zlabel('up (m)', fontsize=8, color=TEXT_COLOR)
    space_axes.tick_params(colors=TEXT_COLOR, labelsize=7)
    space_axes.xaxis.set_major_locator(MaxNLocator(4))
    space_axes.set_title(title, fontsize=10, color=TEXT_COLOR)

    for pane_axis in (space_axes.xaxis, space_axes.yaxis, space_axes.zaxis):
        pane_axis.set_pane_color((1, 1, 1, 0))
        pane_axis._axinfo['grid']['color'] = GRID_COLOR

    # seen head-on the depth axis points at the viewer, so its ticks would pile up;
    # the other view leaves height to the head-on one, so its labels stay clear of the next panel
    if elevation == 0:
        space_axes.set_yticks([])
        space_axes.set_ylabel('')
    else:
        space_axes.set_zticklabels([])
        space_axes.set_zlabel('')

    intrinsics = view.dataset.intrinsics.numpy().astype(np.float64)
    frustum = camera_frustum(intrinsics, view.dataset.image_size)
    space_axes.plot(frustum[:, 0], frustum[:, 1], frustum[:, 2], color=TEXT_COLOR, linewidth=0.8)

    sample_lines = [
        space_axes.plot([], [], [], color=PREDICTION_COLOR, linewidth=1, alpha=0.25)[0]
        for _ in range(num_samples - 1)
    ]
    truth_line, = space_axes.plot([], [], [], color=TRUTH_COLOR, linewidth=2.5, marker='o', markersize=3)
    prediction_line, = space_axes.plot([], [], [], color=PREDICTION_COLOR, linewidth=2, marker='o', markersize=3)

    return {
        'truth':      truth_line,
        'prediction': prediction_line,
        'samples':    sample_lines,
    }


def style_axes(axes: plt.Axes):
    for spine in axes.spines.values():
        spine.set_color(GRID_COLOR)

    axes.tick_params(colors=TEXT_COLOR, labelsize=8)


def main(config: Config):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = PoseDiff.from_checkpoint(config.checkpoint, device).to(memory_format=torch.channels_last)

    views = [build_view(model, config, False)] if config.compare_captured else []
    views.append(build_view(model, config, config.canonical_camera))

    joint_view = views[-1] if views[-1].predicted_angles is not None else None
    num_frames = len(views[-1].ground_truth)
    num_rows = len(views)

    figure = plt.figure(figsize=(16.0, 4.0 * num_rows if num_rows > 1 else 4.4), dpi=100)
    grid = figure.add_gridspec(
        num_rows,
        4,
        width_ratios=[1.2, 1.0, 1.0, 1.0] if joint_view else [1.2, 1.0, 1.0, 0.01],
        left=0.01,
        right=0.985,
        top=0.93,
        bottom=0.08,
        wspace=0.25,
        hspace=0.3
    )

    artists = []
    for row_index, view in enumerate(views):
        image_axes = figure.add_subplot(grid[row_index, 0])
        image_axes.set_axis_off()
        image_axes.set_title(view.title, fontsize=10, color=TEXT_COLOR)

        intrinsics = view.dataset.intrinsics.numpy().astype(np.float64)

        image_artist = image_axes.imshow(network_image(view.dataset, 0))

        sample_lines = [
            image_axes.plot([], [], color=PREDICTION_COLOR, linewidth=1, alpha=0.25)[0]
            for _ in range(config.num_samples - 1)
        ]
        truth_line, = image_axes.plot([], [], color=OVERLAY_TRUTH, linewidth=2.5, marker='o', markersize=3)
        prediction_line, = image_axes.plot([], [], color=PREDICTION_COLOR, linewidth=2, marker='o', markersize=3)

        spaces = [
            add_space_axes(figure, grid[row_index, column], view, title, elevation, azimuth, zoom, config.num_samples)
            for column, (title, elevation, azimuth, zoom)
            in enumerate(SPACE_VIEWS, start=1)
        ]

        artists.append({
            'view':       view,
            'intrinsics': intrinsics,
            'image':      image_artist,
            'truth':      truth_line,
            'prediction': prediction_line,
            'samples':    sample_lines,
            'spaces':     spaces,
        })

    cursors = []
    if joint_view is not None:
        joint_grid = grid[:, 3].subgridspec(7, 1, hspace=0.15)
        frame_axis = np.arange(num_frames) / config.fps

        true_degrees = np.degrees(joint_view.joint_angles)  # num_frames, 7
        # a full turn apart is the same arm, so predictions are drawn within half a turn of the truth
        predicted_degrees = true_degrees + np.degrees(
            wrap_angle(joint_view.predicted_angles[:, 0] - joint_view.joint_angles)
        )  # num_frames, 7

        # one span in degrees for every joint, so the size of a gap means the same in each panel
        both_degrees = np.stack([true_degrees, predicted_degrees])  # 2, num_frames, 7
        centers = (both_degrees.max(axis=(0, 1)) + both_degrees.min(axis=(0, 1))) / 2  # 7
        half_span = max(20.0, (both_degrees.max(axis=(0, 1)) - both_degrees.min(axis=(0, 1))).max() / 2 + 5)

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

    def draw_frame(frame_index: int):
        for row in artists:
            view = row['view']

            row['image'].set_data(network_image(view.dataset, frame_index))

            truth_pixels = project(view.ground_truth[frame_index], row['intrinsics'])  # num_keypoints, 2

            # num_samples, num_keypoints, 2
            prediction_pixels = project(view.prediction[frame_index], row['intrinsics'])

            row['truth'].set_data(truth_pixels[:, 0], truth_pixels[:, 1])
            row['prediction'].set_data(prediction_pixels[0, :, 0], prediction_pixels[0, :, 1])

            truth = view.ground_truth[frame_index]  # num_keypoints, 3
            samples = view.prediction[frame_index]  # num_samples, num_keypoints, 3

            for sample_line, sample_pixels in zip(row['samples'], prediction_pixels[1:]):
                sample_line.set_data(sample_pixels[:, 0], sample_pixels[:, 1])

            for space in row['spaces']:
                space['truth'].set_data_3d(*to_plot_frame(truth).T)
                space['prediction'].set_data_3d(*to_plot_frame(samples[0]).T)

                for space_sample_line, sample in zip(space['samples'], samples[1:]):
                    space_sample_line.set_data_3d(*to_plot_frame(sample).T)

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

    if config.gif_seconds > 0:
        gif_path = output_path.with_suffix('.gif')
        palette_filter = (
            f'fps=12,scale={config.gif_width}:-1:flags=lanczos,'
            'split[frames][copy];[copy]palettegen=max_colors=128[palette];[frames][palette]paletteuse'
        )

        subprocess.run(
            [
                'ffmpeg', '-y', '-loglevel', 'error',
                '-t', str(config.gif_seconds),
                '-i', str(output_path),
                '-vf', palette_filter,
                str(gif_path),
            ],
            check=True
        )
        print(f'Wrote {gif_path}')


if __name__ == '__main__':
    config = tyro.cli(Config)

    main(config)
