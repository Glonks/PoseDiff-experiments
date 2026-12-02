import json
import math
import time
import hydra
import torch
import numpy as np

from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from hydra.core.hydra_config import HydraConfig

from .models import PoseDiff, build_pose_output
from .metrics import evaluate
from .evaluate import run_inference, kinematic_metrics
from .config import Config, register_configs
from .datasets import DreamDataset, split_indices


def warmup_cosine(warmup_steps: int, total_steps: int):
    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))

        return 0.5 * (1 + math.cos(math.pi * progress))

    return schedule


def build_optimizer(model: PoseDiff, config: Config) -> torch.optim.Optimizer:
    trunk_parameters = list(model.encoder.trunk.parameters())
    trunk_parameter_ids = {id(parameter) for parameter in trunk_parameters}

    head_parameters = [
        parameter
        for parameter
        in model.parameters()
        if id(parameter) not in trunk_parameter_ids and parameter.requires_grad
    ]

    # all of a fine-tuned trunk, or the unfrozen last blocks of a frozen one
    trainable_trunk_parameters = [parameter for parameter in trunk_parameters if parameter.requires_grad]

    parameter_groups = [{'params': head_parameters, 'lr': config.train.learning_rate}]
    if trainable_trunk_parameters:
        parameter_groups.append({'params': trainable_trunk_parameters, 'lr': config.train.backbone_learning_rate})

    return torch.optim.AdamW(parameter_groups, weight_decay=config.train.weight_decay)


def train_one_epoch(
    model: PoseDiff,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: Config,
    epoch: int,
    step: int
) -> tuple[float, int]:
    model.train()

    losses = []
    start_time = time.time()
    total_steps = config.train.num_epochs * len(loader)

    for batch in loader:
        image = (
            batch['image']
            .to(model.device, non_blocking=True)
            .to(memory_format=torch.channels_last)  # batch_size, 3, height, width
        )
        keypoints = batch['keypoints'].to(model.device, non_blocking=True)  # batch_size, num_keypoints, 3
        joint_angles = batch['joint_angles'].to(model.device, non_blocking=True)  # batch_size, 7

        with torch.autocast(model.device, dtype=torch.bfloat16, enabled=config.train.amp):
            loss = model.compute_loss(image, keypoints, joint_angles)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        step += 1

        if step % 100 == 0:
            images_per_second = len(losses) * config.train.batch_size / (time.time() - start_time)

            print(
                f'epoch {epoch} step {step}/{total_steps} '
                f'loss {np.mean(losses[-100:]):.4f} {images_per_second:.0f} img/s',
                flush=True
            )

    return float(np.mean(losses)), step


def eval_one_epoch(model: PoseDiff, dataset: DreamDataset, config: Config) -> dict[str, float]:
    results = run_inference(
        model,
        dataset,
        batch_size=2 * config.train.batch_size,
        num_workers=config.data.num_workers
    )

    prediction, ground_truth = results['prediction'][:, 0], results['ground_truth']

    metrics = evaluate(prediction, ground_truth, dataset.intrinsics.numpy().astype(np.float64))
    metrics.update(kinematic_metrics(model, results['vectors'][:, 0], ground_truth, results['joint_angles']))

    return metrics


def main(config: Config, run_dir: Path):
    print(config)

    torch.manual_seed(config.train.seed)
    np.random.seed(config.train.seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    run_dir.mkdir(parents=True, exist_ok=True)

    # data
    train_directory = Path(config.data.root).expanduser() / config.data.train_set
    index = DreamDataset.build_index(train_directory, config.keypoint_names)

    train_indices, val_indices = split_indices(len(index.image_names), config.data.val_fraction, config.train.seed)
    if config.data.max_train_frames:
        train_indices = train_indices[:config.data.max_train_frames]
    val_indices = val_indices[:config.train.val_samples]

    target_mean, target_std = build_pose_output(config).statistics(
        index.keypoints[train_indices],
        index.joint_angles[train_indices],
        config.data.target_norm
    )
    print(f'Train frames {len(train_indices)}, val frames {len(val_indices)}, target std {target_std.round(3)}')

    image_size = (config.data.image_height, config.data.image_width)

    train_dataset = DreamDataset(
        train_directory,
        config.keypoint_names,
        image_size,
        config.data.color_jitter,
        train_indices,
        camera_window_probability=config.data.camera_window_probability,
        camera_window_max_zoom=config.data.camera_window_max_zoom
    )
    val_dataset = DreamDataset(train_directory, config.keypoint_names, image_size, frame_indices=val_indices)

    train_loader = DataLoader(
        train_dataset,
        config.train.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.data.num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4
    )

    # model and optimization
    model = PoseDiff(config, target_mean, target_std, device).to(memory_format=torch.channels_last)

    optimizer = build_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        warmup_cosine(config.train.warmup_steps, config.train.num_epochs * len(train_loader))
    )

    num_trainable = sum(
        parameter.numel()
        for group
        in optimizer.param_groups
        for parameter
        in group['params']
    )
    print(f'Trainable parameters: {num_trainable / 1e6:.2f}M')

    step = 0
    with open(run_dir / 'log.jsonl', 'a') as log_file:
        for epoch in range(config.train.num_epochs):
            start_time = time.time()

            train_loss, step = train_one_epoch(model, train_loader, optimizer, scheduler, config, epoch, step)

            record = {
                'epoch':         epoch,
                'step':          step,
                'train_loss':    train_loss,
                'epoch_seconds': time.time() - start_time,
            }

            is_last_epoch = epoch + 1 == config.train.num_epochs
            if (epoch + 1) % config.train.eval_every == 0 or is_last_epoch:
                record['val'] = eval_one_epoch(model, val_dataset, config)

                print(
                    f'[val] epoch {epoch} ADD {record["val"]["add_mean_mm"]:.1f}mm '
                    f'AUC {record["val"]["auc_100mm"]:.3f} '
                    f'depth {record["val"]["depth_median_mm"]:.1f}mm '
                    f'lateral {record["val"]["lateral_median_mm"]:.1f}mm' +
                    (
                        f' joints {record["val"]["joint_error_mean_deg"]:.1f}deg '
                        f'base {record["val"]["base_rotation_median_deg"]:.1f}deg '
                        f'{record["val"]["base_translation_median_mm"]:.1f}mm'
                        if 'joint_error_mean_deg' in record['val']
                        else ''
                    ),
                    flush=True
                )

            log_file.write(json.dumps(record) + '\n')
            log_file.flush()

            torch.save({
                'epoch':       epoch,
                'model':       model.state_dict(),
                'optimizer':   optimizer.state_dict(),
                'scheduler':   scheduler.state_dict(),
                'config':      config,
                'target_mean': target_mean,
                'target_std':  target_std,
            }, run_dir / 'last.pt')

    print('Done')


register_configs()


# the resolved config is saved by Hydra in <run_dir>/.hydra/config.yaml
@hydra.main(version_base='1.3', config_path='../../configs', config_name='train')
def hydra_main(dict_config: DictConfig):
    config: Config = OmegaConf.to_object(dict_config)  # type: ignore

    main(config, Path(HydraConfig.get().runtime.output_dir))


if __name__ == '__main__':
    hydra_main()
