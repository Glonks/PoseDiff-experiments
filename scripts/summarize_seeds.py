import json
import re
import tyro
import numpy as np

from pathlib import Path
from dataclasses import dataclass

# ADD mean +- std over seeds: synthetic sets from eval/, real sets resampled to the training camera (eval_canonical/)
SETS = [
    ('test_dr',    'eval',           'synthetic__panda_synth_test_dr'),
    ('test_photo', 'eval',           'synthetic__panda_synth_test_photo'),
    ('azure',      'eval_canonical', 'real__panda-3cam_azure'),
    ('kinect360',  'eval_canonical', 'real__panda-3cam_kinect360'),
    ('realsense',  'eval_canonical', 'real__panda-3cam_realsense'),
    ('orb',        'eval_canonical', 'real__panda-orb'),
]

# on test_dr, kinematic outputs only
KINEMATIC_COLUMNS = [
    ('joints (deg)',    'joint_error_mean_deg'),
    ('base rot (deg)',  'base_rotation_median_deg'),
    ('base trans (mm)', 'base_translation_median_mm'),
]


@dataclass
class Config:
    runs_dir:  str = 'runs'
    min_seeds: int = 2  # only experiments with at least this many finished seeds
    output:    str = 'runs/summary_seeds.md'


def read_metrics(run_dir: Path, eval_dir: str, file_stem: str) -> dict:
    path = run_dir / eval_dir / f'{file_stem}.json'

    return json.loads(path.read_text()) if path.exists() else {}


def format_spread(values: list[float]) -> str:
    if not values:
        return ''

    return f'{np.mean(values):.1f} ± {np.std(values):.1f}' if len(values) > 1 else f'{values[0]:.1f}'


def main(config: Config):
    runs_by_experiment: dict[str, list[Path]] = {}
    for run_dir in sorted(Path(config.runs_dir).iterdir()):
        if run_dir.is_dir() and (run_dir / 'DONE').exists():
            experiment = re.sub(r'_seed\d+$', '', run_dir.name)
            runs_by_experiment.setdefault(experiment, []).append(run_dir)

    columns = ['run', 'seeds'] + [name for name, _, _ in SETS] + [name for name, _ in KINEMATIC_COLUMNS]
    lines = [
        '| ' + ' | '.join(columns) + ' |',
        '|' + '---|' * len(columns),
    ]

    for experiment, run_dirs in runs_by_experiment.items():
        if len(run_dirs) < config.min_seeds:
            continue

        cells = [experiment, str(len(run_dirs))]

        for _, eval_dir, file_stem in SETS:
            values = [
                metrics['add_mean_mm']
                for metrics
                in (read_metrics(run_dir, eval_dir, file_stem) for run_dir in run_dirs)
                if metrics
            ]
            cells.append(format_spread(values))

        for _, key in KINEMATIC_COLUMNS:
            values = [
                metrics[key]
                for metrics
                in (read_metrics(run_dir, 'eval', SETS[0][2]) for run_dir in run_dirs)
                if key in metrics
            ]
            cells.append(format_spread(values))

        lines.append('| ' + ' | '.join(cells) + ' |')

    table = '\n'.join(lines)
    print(table)

    Path(config.output).write_text(table + '\n')


if __name__ == '__main__':
    config = tyro.cli(Config)

    main(config)
