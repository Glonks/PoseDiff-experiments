import json
import tyro
import numpy as np

from pathlib import Path
from dataclasses import dataclass, field

from posediff.datasets import DreamDataset
from posediff.config import KEYPOINT_NAMES, TEST_SETS
from posediff.metrics import bone_lengths, ray_decomposition, rigid_pnp_depth_floor

# How well-posed is depth on each DREAM set, before any learning? Reports the keypoint spread (what
# predicting the mean gets wrong), bone-length rigidity, and the rigid-shape PnP floor: with the exact
# 3D shape known and noisy 2D keypoints, how much larger depth error is than lateral error


@dataclass
class Config:
    data_root:    str         = '~/data/dream'
    sets:         list[str]   = field(default_factory=lambda: ['synthetic/panda_synth_train_dr'] + TEST_SETS)
    num_frames:   int         = 500
    pixel_sigmas: list[float] = field(default_factory=lambda: [1.0, 2.0])
    image_height: int         = 240
    image_width:  int         = 320
    output:       str         = 'runs/geometry_floor.json'


def analyze_set(dataset: DreamDataset, config: Config) -> dict:
    keypoints = dataset.index.keypoints  # num_frames, num_keypoints, 3
    intrinsics = dataset.intrinsics.numpy().astype(np.float64)

    selected = (
        np.linspace(0, len(keypoints) - 1, min(config.num_frames, len(keypoints)))
        .round()
        .astype(int)
    )

    mean_keypoint = keypoints.reshape(-1, 3).mean(axis=0)
    depth_errors, lateral_errors = ray_decomposition(np.broadcast_to(mean_keypoint, keypoints.shape), keypoints)

    bones = bone_lengths(keypoints) * 1000

    pnp_floor = [
        rigid_pnp_depth_floor(keypoints[selected], intrinsics, pixel_sigma)
        for pixel_sigma
        in config.pixel_sigmas
    ]

    return {
        'num_frames':                len(keypoints),
        'focal_px_raw':              float(dataset.index.intrinsics[0, 0]),
        'focal_px_network_input':    float(intrinsics[0, 0]),
        'mean_depth_m':              float(keypoints[..., 2].mean()),
        'keypoint_std_m':            keypoints.reshape(-1, 3).std(axis=0).round(4).tolist(),
        'mean_predictor_depth_mm':   float(np.abs(depth_errors).mean() * 1000),
        'mean_predictor_lateral_mm': float(lateral_errors.mean() * 1000),
        'bone_length_mean_mm':       bones.mean(axis=0).round(1).tolist(),
        'bone_length_std_mm':        bones.std(axis=0).round(2).tolist(),
        'pnp_floor':                 pnp_floor,
    }


def main(config: Config):
    print(config)

    data_root = Path(config.data_root).expanduser()

    results = {}
    for set_name in config.sets:
        if not (data_root / set_name).exists():
            print(f'Skipping {set_name}: not found under {data_root}')
            continue

        dataset = DreamDataset(data_root / set_name, KEYPOINT_NAMES, (config.image_height, config.image_width))

        results[set_name] = analyze_set(dataset, config)

        print(set_name, json.dumps(results[set_name]))

    Path(config.output).parent.mkdir(parents=True, exist_ok=True)

    with open(config.output, 'w') as file:
        json.dump(results, file, indent=1)


if __name__ == '__main__':
    config = tyro.cli(Config)

    main(config)
