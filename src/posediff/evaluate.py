import json
import tyro
import torch
import numpy as np

from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from torch.utils.data import DataLoader

from .models import PoseDiff
from .metrics import evaluate
from .datasets import DreamDataset


@dataclass
class Config:
    checkpoint:       str
    test_sets:        Optional[list[str]] = None  # defaults to the test sets the model was configured with
    num_samples:      int                 = 1
    batch_size:       int                 = 128
    max_frames:       Optional[int]       = 6000  # evenly spaced subsample of larger sets
    # resample every test image into the training camera (focal length and principal point),
    # which removes the apparent-size-to-distance mismatch between cameras
    canonical_camera: bool                = False


@torch.no_grad()
def run_inference(
    model: PoseDiff,
    dataset: DreamDataset,
    batch_size: int = 128,
    num_workers: int = 8,
    num_samples: int = 1,
    seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    was_training = model.training
    model.eval()

    generator = torch.Generator(device=model.device).manual_seed(seed)
    loader = DataLoader(dataset, batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    predictions, ground_truths = [], []
    for batch in loader:
        image = (
            batch['image']
            .to(model.device, non_blocking=True)
            .to(memory_format=torch.channels_last)
        )

        with torch.autocast(model.device, dtype=torch.bfloat16, enabled=model.device == 'cuda'):
            features = model.features(image)

        # sampling runs in fp32: the denoising loop is cheap and precision matters at the end
        prediction = model.predict(features.float(), num_samples, generator)  # batch_size, num_samples, num_keypoints, 3

        predictions.append(prediction.cpu().numpy())
        ground_truths.append(batch['keypoints'].numpy())

    model.train(was_training)

    return (
        np.concatenate(predictions).astype(np.float64),
        np.concatenate(ground_truths).astype(np.float64)
    )


def spearman_correlation(first: np.ndarray, second: np.ndarray) -> float:
    first_ranks = np.argsort(np.argsort(first))
    second_ranks = np.argsort(np.argsort(second))

    return float(np.corrcoef(first_ranks, second_ranks)[0, 1])


def sample_spread_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    mean_prediction = prediction.mean(axis=1)  # num_frames, num_keypoints, 3

    spreads = (
        np.linalg.norm(prediction - mean_prediction[:, None], axis=-1)
        .mean(axis=(1, 2))  # num_frames
    )
    errors = (
        np.linalg.norm(mean_prediction - ground_truth, axis=-1)
        .mean(axis=-1)  # num_frames
    )

    return {
        'sample_spread_mm':      float(spreads.mean() * 1000),
        'spread_error_spearman': spearman_correlation(spreads, errors),
        'spread_z_over_xy':      float(prediction[..., 2].std(axis=1).mean() / prediction[..., :2].std(axis=1).mean()),
    }


def main(config: Config):
    print(config)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = PoseDiff.from_checkpoint(config.checkpoint, device).to(memory_format=torch.channels_last)
    model_config = model.config

    output_dir = Path(config.checkpoint).parent / ('eval_canonical' if config.canonical_camera else 'eval')
    output_dir.mkdir(exist_ok=True)

    data_root = Path(model_config.data.root).expanduser()
    image_size = (model_config.data.image_height, model_config.data.image_width)

    target_intrinsics = (
        DreamDataset(data_root / model_config.data.train_set, model_config.keypoint_names, image_size)
        .intrinsics
        .numpy()
        .astype(np.float64)
        if config.canonical_camera
        else None
    )

    for set_name in config.test_sets or model_config.data.test_sets:
        if not (data_root / set_name).exists():
            print(f'Skipping {set_name}: not found under {data_root}')
            continue

        dataset = DreamDataset(
            data_root / set_name,
            model_config.keypoint_names,
            image_size,
            target_intrinsics=target_intrinsics
        )
        if config.max_frames and len(dataset) > config.max_frames:
            dataset.frame_indices = (
                np.linspace(0, len(dataset) - 1, config.max_frames)
                .round()
                .astype(int)
            )

        prediction, ground_truth = run_inference(
            model,
            dataset,
            config.batch_size,
            model_config.data.num_workers,
            config.num_samples
        )
        intrinsics = dataset.intrinsics.numpy().astype(np.float64)

        metrics = evaluate(prediction[:, 0], ground_truth, intrinsics)
        metrics['focal_px_network_input'] = float(intrinsics[0, 0])

        if config.num_samples > 1:
            metrics.update(sample_spread_metrics(prediction, ground_truth))

        file_stem = set_name.replace('/', '__')

        with open(output_dir / f'{file_stem}.json', 'w') as file:
            json.dump(metrics, file, indent=1)

        np.savez_compressed(
            output_dir / f'{file_stem}.npz',
            prediction=prediction.astype(np.float32),
            ground_truth=ground_truth.astype(np.float32),
            intrinsics=intrinsics,
            frame_indices=dataset.frame_indices
        )

        print(
            f'{set_name}: ADD {metrics["add_mean_mm"]:.1f}mm AUC {metrics["auc_100mm"]:.3f} '
            f'depth {metrics["depth_median_mm"]:.1f}mm lateral {metrics["lateral_median_mm"]:.1f}mm '
            f'scale {metrics["optimal_scale_median"]:.3f}',
            flush=True
        )


if __name__ == '__main__':
    config = tyro.cli(Config)

    main(config)
