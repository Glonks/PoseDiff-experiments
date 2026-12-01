import json
import tyro
import numpy as np

from pathlib import Path
from dataclasses import dataclass

from posediff.metrics import (
    project,
    bone_lengths,
    area_under_curve,
    average_distance,
    ray_decomposition,
    optimal_ray_scale
)

# depth_excess = (model depth error / model lateral error) / (rigid PnP floor ratio)
# near 1: depth is as good as the model's own 2D accuracy allows for a known rigid shape
# well above 1: depth is worse than geometry demands, the model is not using shape and scale cues

COLUMNS = [
    'run',
    'set',
    'ADD',
    'AUC',
    'depth_med',
    'lateral_med',
    'depth/lateral',
    'floor',
    'depth_excess',
    'reproj_px',
    'scale*',
    'ADD@scale*',
    'bone_err',
]


@dataclass
class Config:
    runs_dir: str = 'runs'
    eval_dir: str = 'eval'  # or eval_canonical, see evaluate.py --canonical-camera
    floor:    str = 'runs/geometry_floor.json'
    output:   str = 'runs/summary.md'


def summarize_run(run_name: str, set_name: str, results: np.lib.npyio.NpzFile, floor: dict) -> dict:
    prediction = results['prediction'][:, 0].astype(np.float64)
    ground_truth = results['ground_truth'].astype(np.float64)
    intrinsics = results['intrinsics']

    distances = average_distance(prediction, ground_truth)

    depth_errors, lateral_errors = ray_decomposition(prediction, ground_truth)
    depth_median = np.median(np.abs(depth_errors))
    lateral_median = np.median(lateral_errors)

    floor_ratio = (
        floor
        .get(set_name, {})
        .get('pnp_floor', [{}])[0]
        .get('depth_over_lateral', np.nan)
    )

    scales = optimal_ray_scale(prediction, ground_truth)

    reprojection_errors = np.linalg.norm(
        project(prediction, intrinsics) - project(ground_truth, intrinsics),
        axis=-1
    )

    return {
        'run':           run_name,
        'set':           set_name.split('/')[-1],
        'ADD':           distances.mean() * 1000,
        'AUC':           area_under_curve(distances),
        'depth_med':     depth_median * 1000,
        'lateral_med':   lateral_median * 1000,
        'depth/lateral': depth_median / lateral_median,
        'floor':         floor_ratio,
        'depth_excess':  (depth_median / lateral_median) / floor_ratio,
        'reproj_px':     np.median(reprojection_errors),
        'scale*':        np.median(scales),
        'ADD@scale*':    average_distance(scales[:, None, None] * prediction, ground_truth).mean() * 1000,
        'bone_err':      np.abs(bone_lengths(prediction) - bone_lengths(ground_truth)).mean() * 1000,
    }


def format_value(value) -> str:
    if isinstance(value, str):
        return value

    return f'{value:.3f}' if abs(value) < 10 else f'{value:.1f}'


def main(config: Config):
    floor = json.loads(Path(config.floor).read_text()) if Path(config.floor).exists() else {}

    rows = []
    for results_path in sorted(Path(config.runs_dir).glob(f'*/{config.eval_dir}/*.npz')):
        run_name = results_path.parent.parent.name
        set_name = results_path.stem.replace('__', '/')

        rows.append(summarize_run(run_name, set_name, np.load(results_path), floor))

    rows.sort(key=lambda row: (row['set'], row['run']))

    lines = [
        '| ' + ' | '.join(COLUMNS) + ' |',
        '|' + '---|' * len(COLUMNS),
    ]
    lines += [
        '| ' + ' | '.join(format_value(row[column]) for column in COLUMNS) + ' |'
        for row
        in rows
    ]

    table = '\n'.join(lines)
    print(table)

    Path(config.output).write_text(table + '\n')
    Path(config.output).with_suffix('.json').write_text(json.dumps(rows, indent=1, default=float))


if __name__ == '__main__':
    config = tyro.cli(Config)

    main(config)
