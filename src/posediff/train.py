"""Train PoseDiff.

    python -m posediff.train configs/base.yaml configs/exp/gap_frozen.yaml [key.sub=value ...]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .config import Config, config_from_dict, load_config, to_dict
from .data.dream import DreamDataset, build_index, split_indices, target_stats
from .evaluate import run_inference
from .metrics import evaluate
from .models.posediff import PoseDiff


def load_checkpoint(path: str | Path, device="cpu") -> tuple[PoseDiff, Config]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"])
    model = PoseDiff(cfg, ckpt["target_mean"], ckpt["target_std"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))
    return f


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", help="YAML files (merged left to right), then key=value overrides")
    args = parser.parse_args(argv)
    files = [a for a in args.configs if "=" not in a]
    overrides = [a for a in args.configs if "=" in a]
    cfg = load_config(files, overrides)

    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(to_dict(cfg), f, sort_keys=False)

    root = Path(cfg.data.root).expanduser()
    train_dir = root / cfg.data.train
    index = build_index(train_dir, cfg.keypoint_names)
    tr_idx, va_idx = split_indices(len(index.image_paths), cfg.data.val_fraction, cfg.train.seed)
    if cfg.data.max_train_frames:
        tr_idx = tr_idx[: cfg.data.max_train_frames]
    va_idx = va_idx[: cfg.train.val_samples]
    mean, std = target_stats(index.keypoints[tr_idx], cfg.data.target_norm)
    print(f"train frames {len(tr_idx)}  val frames {len(va_idx)}  target mean {mean.round(3)} std {std.round(3)}")

    hw = (cfg.data.image_height, cfg.data.image_width)
    train_ds = DreamDataset(train_dir, cfg.keypoint_names, hw, cfg.data.color_jitter, tr_idx)
    val_ds = DreamDataset(train_dir, cfg.keypoint_names, hw, 0.0, va_idx)
    loader = DataLoader(train_ds, cfg.train.batch_size, shuffle=True, drop_last=True,
                        num_workers=cfg.data.num_workers, pin_memory=True, persistent_workers=True,
                        prefetch_factor=4)

    model = PoseDiff(cfg, mean, std).to(device).to(memory_format=torch.channels_last)
    trunk = list(model.encoder.trunk.parameters())
    trunk_ids = {id(p) for p in trunk}
    head = [p for p in model.parameters() if id(p) not in trunk_ids and p.requires_grad]
    groups = [{"params": head, "lr": cfg.train.lr}]
    if not cfg.encoder.freeze:
        groups.append({"params": trunk, "lr": cfg.train.backbone_lr})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.train.weight_decay)
    total = cfg.train.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg.train.warmup_steps, total))
    n_params = sum(p.numel() for g in groups for p in g["params"])
    print(f"trainable parameters: {n_params / 1e6:.2f}M  steps: {total}")

    log = open(run_dir / "log.jsonl", "a")
    step = 0
    for epoch in range(cfg.train.epochs):
        model.train()
        t0, running = time.time(), []
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True).to(memory_format=torch.channels_last)
            kp = batch["keypoints"].to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=cfg.train.amp):
                loss = model.loss(image, kp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running.append(loss.item())
            step += 1
            if step % 100 == 0:
                rate = len(running) * cfg.train.batch_size / (time.time() - t0)
                print(f"ep {epoch} step {step}/{total} loss {np.mean(running[-100:]):.4f} {rate:.0f} img/s", flush=True)

        record = {"epoch": epoch, "step": step, "train_loss": float(np.mean(running)),
                  "epoch_seconds": time.time() - t0}
        if (epoch + 1) % cfg.train.eval_every == 0 or epoch + 1 == cfg.train.epochs:
            pred, gt, K = run_inference(model, val_ds, device, cfg.train.batch_size * 2, cfg.data.num_workers)
            record["val"] = evaluate(pred[:, 0], gt, K)
            v = record["val"]
            print(f"[val] ep {epoch} ADD {v['add_mean_mm']:.1f}mm AUC {v['auc_100mm']:.3f} "
                  f"|x|{v['abs_x_mm']:.1f} |y|{v['abs_y_mm']:.1f} |z|{v['abs_z_mm']:.1f} "
                  f"reproj {v['reproj_px']:.2f}px", flush=True)
        log.write(json.dumps(record) + "\n"); log.flush()
        torch.save({"model": model.state_dict(), "config": to_dict(cfg), "target_mean": mean,
                    "target_std": std, "epoch": epoch}, run_dir / "last.pt")
    print("done")


if __name__ == "__main__":
    main()
