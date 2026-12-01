"""Evaluate a checkpoint on the test sets.

    python -m posediff.evaluate runs/<name>/last.pt [--sets synthetic/panda_synth_test_dr ...] [--samples 5]

Writes `<run>/eval/<set>.json` (metrics) and `<run>/eval/<set>.npz` (predictions, gt, intrinsics).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data.dream import DreamDataset
from .metrics import evaluate


@torch.no_grad()
def run_inference(model, dataset, device, batch_size=128, num_workers=8, num_samples=1, seed=0):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    loader = DataLoader(dataset, batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    preds, gts = [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            feat = model.features(image)
        # Sampling runs in fp32: the denoising loop is cheap and precision matters at the end.
        pred = model.predict_from_features(feat.float(), num_samples, gen)
        preds.append(pred.cpu().numpy()); gts.append(batch["keypoints"].numpy())
    model.train()
    return (np.concatenate(preds).astype(np.float64), np.concatenate(gts).astype(np.float64),
            dataset.K.numpy().astype(np.float64))


def main(argv=None) -> None:
    from .train import load_checkpoint

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--sets", nargs="*", default=None)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_checkpoint(args.checkpoint, device)
    model.to(memory_format=torch.channels_last)
    out_dir = Path(args.checkpoint).parent / "eval"
    out_dir.mkdir(exist_ok=True)
    root = Path(cfg.data.root).expanduser()
    hw = (cfg.data.image_height, cfg.data.image_width)

    for name in args.sets or cfg.data.test:
        directory = root / name
        if not directory.exists():
            print(f"skip {name}: not found"); continue
        ds = DreamDataset(directory, cfg.keypoint_names, hw)
        if args.max_frames and len(ds) > args.max_frames:
            ds.indices = np.linspace(0, len(ds) - 1, args.max_frames).round().astype(int)
        pred, gt, K = run_inference(model, ds, device, args.batch_size, cfg.data.num_workers, args.samples)
        metrics = evaluate(pred[:, 0], gt, K)
        metrics["focal_px_net_input"] = float(K[0, 0])
        if args.samples > 1:
            spread = np.linalg.norm(pred - pred.mean(1, keepdims=True), axis=-1).mean((1, 2))
            err = np.linalg.norm(pred.mean(1) - gt, axis=-1).mean(-1)
            metrics["sample_spread_mm"] = float(spread.mean() * 1000)
            metrics["spread_error_spearman"] = float(_spearman(spread, err))
            z_spread = pred[..., 2].std(1).mean()
            xy_spread = pred[..., :2].std(1).mean()
            metrics["spread_z_over_xy"] = float(z_spread / xy_spread)
        key = name.replace("/", "__")
        with open(out_dir / f"{key}.json", "w") as f:
            json.dump(metrics, f, indent=1)
        np.savez_compressed(out_dir / f"{key}.npz", pred=pred.astype(np.float32), gt=gt.astype(np.float32),
                            K=K, frames=ds.indices)
        print(f"{name}: ADD {metrics['add_mean_mm']:.1f}mm  AUC {metrics['auc_100mm']:.3f}  "
              f"|x| {metrics['abs_x_mm']:.1f} |y| {metrics['abs_y_mm']:.1f} |z| {metrics['abs_z_mm']:.1f}  "
              f"reproj {metrics['reproj_px']:.1f}px  scale* {metrics['scale_opt_median']:.3f}", flush=True)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    main()
