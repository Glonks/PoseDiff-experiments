import json
import tyro
import torch
import numpy as np
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from pathlib import Path
from dataclasses import dataclass, field
from matplotlib.colors import LinearSegmentedColormap

from posediff.models import PoseDiff
from posediff.metrics import project
from posediff.datasets import DreamDataset
from posediff.datasets.dream_dataset import IMAGENET_MEAN, IMAGENET_STD

# Does the network know where the robot is in the image, and does pooling hide it?
#   probe:    ridge regression from pooled features to 2D keypoints and depth, fitted on one half of the
#             test set and scored on the other; the trunk GAP and the head's own condition vector
#   shift:    translate the image by dx pixels; a model that reads position moves its projected
#             prediction by dx (slope 1), a model that ignores the image does not move (slope 0)
#   saliency: SmoothGrad of the predicted hand position with respect to the image, backpropagated
#             through the whole diffusion sampler with its noise fixed

RUN_COLORS = {
    'gap_frozen_diff':       '#257de0',
    'gap_ft_diff':           '#f47230',
    'attention_frozen_diff': '#00b894',
    'attention_ft_diff':     '#f2a600',
    'flatten_ft_diff':       '#ee7fac',
}

TEXT_COLOR = '#3d3d3d'
GRID_COLOR = '#e4e4e4'
HAND_INDEX = -1


@dataclass
class Config:
    runs_dir:          str         = 'runs'
    runs:              list[str]   = field(default_factory=lambda: list(RUN_COLORS))
    test_set:          str         = 'synthetic/panda_synth_test_dr'
    output_dir:        str         = 'docs/figures'
    probe_frames:      int         = 4000
    shift_frames:      int         = 512
    shifts:            list[int]   = field(default_factory=lambda: [-48, -32, -16, 0, 16, 32, 48])
    saliency_frames:   int         = 48  # for the saliency concentration number; the figure shows the first few
    figure_frames:     int         = 4
    smoothing_samples: int         = 8
    smoothing_sigma:   float       = 0.15  # in normalized image units
    hand_radius_px:    float       = 24.0
    batch_size:        int         = 64
    seed:              int         = 0


def load_images(dataset: DreamDataset, frame_positions: np.ndarray) -> dict[str, torch.Tensor]:
    samples = [dataset[int(position)] for position in frame_positions]

    return {
        key: torch.stack([torch.as_tensor(sample[key]) for sample in samples])
        for key
        in ('image', 'keypoints', 'projections')
    }


@torch.no_grad()
def pooled_features(model: PoseDiff, images: torch.Tensor, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    trunk_features, condition_features = [], []

    for batch in images.split(batch_size):
        batch = batch.to(model.device)

        with torch.autocast(model.device, dtype=torch.bfloat16, enabled=model.device == 'cuda'):
            feature_map = model.encoder.trunk(batch)
            features = model.features(batch)

        trunk_features.append(feature_map.mean(dim=(2, 3)).float().cpu())  # batch_size, num_channels
        condition_features.append(features.float().cpu())  # batch_size, timestep_dim

    return torch.cat(trunk_features).numpy(), torch.cat(condition_features).numpy()


def ridge_probe(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    test_features: np.ndarray,
    regularizations: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
) -> np.ndarray:
    """Ridge regression with the regularization picked on a held-out fifth of the training half"""
    mean, std = train_features.mean(axis=0), train_features.std(axis=0) + 1e-6
    target_mean = train_targets.mean(axis=0)

    def fit(features: np.ndarray, targets: np.ndarray, regularization: float) -> np.ndarray:
        features = (features - mean) / std
        gram = features.T @ features + regularization * len(features) * np.eye(features.shape[1])

        return np.linalg.solve(gram, features.T @ (targets - target_mean))

    def apply(features: np.ndarray, weights: np.ndarray) -> np.ndarray:
        return ((features - mean) / std) @ weights + target_mean

    num_fit = int(0.8 * len(train_features))
    validation_errors = [
        np.abs(
            apply(train_features[num_fit:], fit(train_features[:num_fit], train_targets[:num_fit], regularization)) -
            train_targets[num_fit:]
        ).mean()
        for regularization
        in regularizations
    ]
    best_regularization = regularizations[int(np.argmin(validation_errors))]

    return apply(test_features, fit(train_features, train_targets, best_regularization))


def probe_errors(prediction: np.ndarray, projections: np.ndarray, depths: np.ndarray) -> dict[str, float]:
    num_keypoints = projections.shape[1]
    predicted_projections = prediction[:, :2 * num_keypoints].reshape(-1, num_keypoints, 2)
    predicted_depths = prediction[:, 2 * num_keypoints:]

    return {
        'pixel_error_px': float(np.linalg.norm(predicted_projections - projections, axis=-1).mean()),
        'depth_error_mm': float(np.abs(predicted_depths - depths).mean() * 1000),
    }


def run_probe(model: PoseDiff, data: dict[str, torch.Tensor], batch_size: int) -> dict[str, dict[str, float]]:
    projections = data['projections'].numpy()
    depths = data['keypoints'][..., 2].numpy()
    targets = np.concatenate([projections.reshape(len(projections), -1), depths], axis=1)

    num_train = len(targets) // 2
    results = {}

    for feature_name, features in zip(('trunk_gap', 'condition'), pooled_features(model, data['image'], batch_size)):
        prediction = ridge_probe(features[:num_train], targets[:num_train], features[num_train:])

        results[feature_name] = probe_errors(prediction, projections[num_train:], depths[num_train:])

    return results


def black_value(device: str) -> torch.Tensor:
    return (
        -torch.tensor(IMAGENET_MEAN, device=device) /
        torch.tensor(IMAGENET_STD, device=device)
    ).view(1, 3, 1, 1)


def shift_images(images: torch.Tensor, shift_x: int) -> torch.Tensor:
    """Translate right by shift_x pixels, filling the uncovered strip with black"""
    shifted = torch.roll(images, shift_x, dims=-1)
    fill = black_value(str(images.device)).expand_as(shifted)

    if shift_x > 0:
        shifted[..., :shift_x] = fill[..., :shift_x]
    elif shift_x < 0:
        shifted[..., shift_x:] = fill[..., shift_x:]

    return shifted


@torch.no_grad()
def predict_projections(
    model: PoseDiff,
    images: torch.Tensor,
    intrinsics: np.ndarray,
    batch_size: int,
    seed: int
) -> np.ndarray:
    predictions = []

    for batch_index, batch in enumerate(images.split(batch_size)):
        # the same sampler noise for every shift, so only the image changes
        generator = torch.Generator(device=model.device).manual_seed(seed + batch_index)

        with torch.autocast(model.device, dtype=torch.bfloat16, enabled=model.device == 'cuda'):
            features = model.features(batch.to(model.device))

        predictions.append(model.predict(features.float(), 1, generator)[:, 0].cpu().numpy())

    return project(np.concatenate(predictions).astype(np.float64), intrinsics)  # num_frames, num_keypoints, 2


def run_shift_test(
    model: PoseDiff,
    images: torch.Tensor,
    intrinsics: np.ndarray,
    shifts: list[int],
    batch_size: int,
    seed: int
) -> dict[str, list[float] | float]:
    reference = predict_projections(model, images, intrinsics, batch_size, seed)

    mean_moves = []
    for shift_x in shifts:
        projections = predict_projections(model, shift_images(images, shift_x), intrinsics, batch_size, seed)

        # median over frames: a few predictions near zero depth project far away and would dominate a mean
        mean_moves.append(float(np.median((projections[..., 0] - reference[..., 0]).mean(axis=-1))))

    slope = np.polyfit(shifts, mean_moves, 1)[0]

    return {'shifts_px': list(shifts), 'predicted_moves_px': mean_moves, 'slope': float(slope)}


def hand_saliency(
    model: PoseDiff,
    image: torch.Tensor,
    num_samples: int,
    sigma: float,
    seed: int
) -> np.ndarray:
    """SmoothGrad of the predicted hand position, summed over x, y and z"""
    generator = torch.Generator(device=model.device).manual_seed(seed)

    noisy_images = (
        image.to(model.device)
        .unsqueeze(0)
        .repeat(num_samples, 1, 1, 1)  # num_samples, 3, height, width
    )
    noisy_images = noisy_images + sigma * torch.randn(noisy_images.shape, device=model.device, generator=generator)
    noisy_images.requires_grad_(True)

    sampler_generator = torch.Generator(device=model.device).manual_seed(seed)
    hand_position = model.predict(model.features(noisy_images), 1, sampler_generator)[:, 0, HAND_INDEX]  # num_samples, 3

    saliency = torch.zeros(image.shape[1:], device=model.device)

    for axis in range(3):
        gradient, = torch.autograd.grad(hand_position[:, axis].sum(), noisy_images, retain_graph=axis < 2)
        saliency += gradient.abs().sum(dim=1).mean(dim=0)  # height, width

    return saliency.cpu().numpy()


def saliency_concentration(saliency: np.ndarray, hand_projection: np.ndarray, radius: float) -> float:
    """Share of the saliency within radius of the true hand, divided by that disc's share of the image"""
    rows, columns = np.mgrid[:saliency.shape[0], :saliency.shape[1]]
    inside = (columns - hand_projection[0]) ** 2 + (rows - hand_projection[1]) ** 2 <= radius ** 2

    return float((saliency[inside].sum() / saliency.sum()) / inside.mean())


def display_image(image: torch.Tensor) -> np.ndarray:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    return (
        (image.cpu() * std + mean)
        .clamp(0, 1)
        .permute(1, 2, 0)  # height, width, 3
        .numpy()
    )


def style_axes(axes: plt.Axes):
    for side in ('top', 'right'):
        axes.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axes.spines[side].set_color(GRID_COLOR)

    axes.tick_params(colors=TEXT_COLOR, labelsize=8)
    axes.grid(color=GRID_COLOR, linewidth=0.6)
    axes.set_axisbelow(True)


def plot_saliency_figure(
    images: torch.Tensor,
    projections: np.ndarray,
    saliencies: dict[str, list[np.ndarray]],
    attention_maps: np.ndarray | None,
    path: Path
):
    saliency_map = LinearSegmentedColormap.from_list('saliency', ['#f4723200', '#f47230ff'])
    attention_colormap = LinearSegmentedColormap.from_list('attention', ['#257de000', '#257de0ff'])

    run_names = list(saliencies)
    num_columns = 1 + len(run_names) + (attention_maps is not None)
    num_rows = len(images)

    figure, axes_grid = plt.subplots(
        num_rows,
        num_columns,
        figsize=(2.3 * num_columns, 1.8 * num_rows),
        squeeze=False
    )

    for row, image in enumerate(images):
        gray = display_image(image).mean(axis=-1)

        panels = [('image + true keypoints', None, None)]
        panels += [(run_name, saliencies[run_name][row], saliency_map) for run_name in run_names]
        if attention_maps is not None:
            panels.append(('attention_ft_diff\nhand query attention', attention_maps[row], attention_colormap))

        for column, (title, heat, colormap) in enumerate(panels):
            axes = axes_grid[row, column]
            axes.axis('off')

            if heat is None:
                axes.imshow(display_image(image))
                axes.plot(
                    projections[row, :, 0],
                    projections[row, :, 1],
                    '-o',
                    color='#ffffff',
                    markersize=3,
                    linewidth=1
                )
                axes.plot(*projections[row, HAND_INDEX], 'o', color='#ec4647', markersize=5)
            else:
                axes.imshow(gray, cmap='gray', vmin=0, vmax=1)
                axes.imshow(
                    heat / (np.percentile(heat, 99.8) + 1e-12),
                    cmap=colormap,
                    vmin=0,
                    vmax=1,
                    extent=(-0.5, gray.shape[1] - 0.5, gray.shape[0] - 0.5, -0.5),
                    interpolation='bilinear' if heat.shape != gray.shape else 'nearest'
                )
                axes.plot(
                    *projections[row, HAND_INDEX],
                    'o',
                    markerfacecolor='none',
                    markeredgecolor='#ec4647',
                    markersize=7
                )

            if row == 0:
                axes.set_title(title, fontsize=8, color=TEXT_COLOR)

    figure.suptitle(
        'What moves the predicted hand: |d hand / d image| (orange), true hand circled in red',
        fontsize=10,
        color=TEXT_COLOR
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_probe_figure(results: dict[str, dict], path: Path):
    run_names = list(results)
    figure, (shift_axes, probe_axes) = plt.subplots(1, 2, figsize=(12, 4.5))

    # left: shift test, one line per run
    style_axes(shift_axes)
    shifts = results[run_names[0]]['shift']['shifts_px']

    shift_axes.plot(
        shifts,
        shifts,
        '--',
        color='#9c9c9c',
        linewidth=1.5,
        label='follows the image exactly (slope 1)'
    )
    for run_name in run_names:
        shift = results[run_name]['shift']

        shift_axes.plot(
            shift['shifts_px'],
            shift['predicted_moves_px'],
            '-o',
            color=RUN_COLORS.get(run_name, TEXT_COLOR),
            linewidth=2,
            markersize=5,
            label=f'{run_name} (slope {shift["slope"]:.2f})'
        )

    shift_axes.set_xlabel('image shifted right by (px)', color=TEXT_COLOR, fontsize=9)
    shift_axes.set_ylabel('predicted keypoints moved right by (px)', color=TEXT_COLOR, fontsize=9)
    shift_axes.set_title('Shift test: does the prediction follow the robot?', color=TEXT_COLOR, fontsize=10)
    shift_axes.legend(fontsize=7, frameon=False, labelcolor=TEXT_COLOR, loc='upper left')

    # right: linear probe of 2D position from the trunk's global-average-pooled features and the head's input
    style_axes(probe_axes)
    positions = np.arange(len(run_names))
    bar_width = 0.38
    largest_error = 0.0

    for offset, (feature_name, label, alpha) in enumerate((
        ('trunk_gap', 'trunk feature map, global average pooled', 1.0),
        ('condition', "head's condition vector", 0.45),
    )):
        values = [results[run_name]['probe'][feature_name]['pixel_error_px'] for run_name in run_names]
        largest_error = max(largest_error, *values)

        bars = probe_axes.bar(
            positions + (offset - 0.5) * bar_width,
            values,
            bar_width - 0.03,
            color=[RUN_COLORS.get(run_name, TEXT_COLOR) for run_name in run_names],
            alpha=alpha,
            label=label
        )
        probe_axes.bar_label(bars, fmt='%.0f', fontsize=7, color=TEXT_COLOR, padding=2)

    mean_baseline = results[run_names[0]]['probe']['mean_baseline_px']
    probe_axes.axhline(
        mean_baseline,
        linestyle='--',
        color='#9c9c9c',
        linewidth=1.5,
        label=f'always predict the mean position ({mean_baseline:.0f} px)'
    )

    probe_axes.set_ylim(0, 1.45 * max(largest_error, mean_baseline))
    probe_axes.set_xticks(positions, [run_name.replace('_', '\n', 1) for run_name in run_names], fontsize=8)
    probe_axes.set_ylabel('linear probe 2D keypoint error (px, held out)', color=TEXT_COLOR, fontsize=9)
    probe_axes.set_title('Is 2D position linearly readable from pooled features?', color=TEXT_COLOR, fontsize=10)
    probe_axes.legend(fontsize=7, frameon=False, labelcolor=TEXT_COLOR, loc='upper right')

    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(config: Config):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    models = {
        run_name: PoseDiff.from_checkpoint(Path(config.runs_dir) / run_name / 'last.pt', device)
        for run_name
        in config.runs
    }
    model_config = next(iter(models.values())).config

    dataset = DreamDataset(
        Path(model_config.data.root).expanduser() / config.test_set,
        model_config.keypoint_names,
        (model_config.data.image_height, model_config.data.image_width)
    )
    intrinsics = dataset.intrinsics.numpy().astype(np.float64)

    generator = np.random.default_rng(config.seed)
    probe_positions = generator.permutation(len(dataset))[:config.probe_frames]
    probe_data = load_images(dataset, probe_positions)

    # shift and saliency use held-out frames with the whole robot at least a shift away from the border,
    # so shifting never pushes it out of view and the true hand is inside the image
    num_probe_train = len(probe_positions) // 2
    projections = probe_data['projections'].numpy()
    margin = max(abs(shift) for shift in config.shifts)
    in_view = (
        (projections[..., 0] >= margin).all(axis=-1) &
        (projections[..., 0] < model_config.data.image_width - margin).all(axis=-1) &
        (projections[..., 1] >= 0).all(axis=-1) &
        (projections[..., 1] < model_config.data.image_height).all(axis=-1)
    )
    in_view_positions = np.flatnonzero(in_view[num_probe_train:]) + num_probe_train

    shift_data = {key: value[in_view_positions[:config.shift_frames]] for key, value in probe_data.items()}
    saliency_data = {key: value[in_view_positions[-config.saliency_frames:]] for key, value in probe_data.items()}
    print(f'{len(in_view_positions)} held-out frames with the robot in view', flush=True)

    mean_baseline_px = float(
        np.linalg.norm(projections[num_probe_train:] - projections[:num_probe_train].mean(axis=0), axis=-1)
        .mean()
    )

    results, saliencies = {}, {}
    for run_name, model in models.items():
        probe = run_probe(model, probe_data, config.batch_size)
        probe['mean_baseline_px'] = mean_baseline_px

        shift = run_shift_test(model, shift_data['image'], intrinsics, config.shifts, config.batch_size, config.seed)

        saliencies[run_name] = [
            hand_saliency(model, image, config.smoothing_samples, config.smoothing_sigma, config.seed)
            for image
            in saliency_data['image']
        ]
        concentrations = [
            saliency_concentration(saliency, projections[HAND_INDEX].numpy(), config.hand_radius_px)
            for saliency, projections
            in zip(saliencies[run_name], saliency_data['projections'])
        ]

        results[run_name] = {
            'probe':                  probe,
            'shift':                  shift,
            'saliency_concentration': float(np.median(concentrations)),
            'saliency_finite':        bool(all(np.isfinite(saliency).all() for saliency in saliencies[run_name])),
        }

        print(
            f'{run_name}: probe trunk {probe["trunk_gap"]["pixel_error_px"]:.1f}px '
            f'condition {probe["condition"]["pixel_error_px"]:.1f}px (mean {mean_baseline_px:.1f}px) | '
            f'shift slope {shift["slope"]:.2f} | '
            f'hand saliency concentration {results[run_name]["saliency_concentration"]:.1f}x',
            flush=True
        )

        model.cpu()
        torch.cuda.empty_cache()

    attention_maps = None
    if 'attention_ft_diff' in models:
        attention_model = models['attention_ft_diff'].to(device)

        with torch.no_grad():
            attention_maps = (
                attention_model.encoder.attention_maps(saliency_data['image'][:config.figure_frames].to(device))
                [:, HAND_INDEX]  # figure_frames, grid_height, grid_width
                .float()
                .cpu()
                .numpy()
            )

    plot_saliency_figure(
        saliency_data['image'][:config.figure_frames],
        saliency_data['projections'][:config.figure_frames].numpy(),
        {run_name: maps[:config.figure_frames] for run_name, maps in saliencies.items()},
        attention_maps,
        output_dir / 'saliency.png'
    )
    plot_probe_figure(results, output_dir / 'position_probe.png')

    (output_dir / 'position_probe.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    config = tyro.cli(Config)

    main(config)
