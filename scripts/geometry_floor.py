"""How well-posed is depth, geometrically, on each DREAM set? No learning involved.

For every set this reports:
  * per-axis spread of the keypoints (what a predict-the-mean model would get wrong),
  * bone-length variability (is the morphology really rigid along the chain?),
  * the rigid-shape PnP floor: with the exact 3D shape known and sigma-pixel 2D noise,
    how much larger is depth error than lateral error?

    python scripts/geometry_floor.py ~/data/dream [--frames 500] [--sigma 1 2 4]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from posediff.config import Config
from posediff.data.dream import DreamDataset
from posediff.metrics import bone_lengths, ray_decomposition, rigid_pnp_depth_amplification


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--frames", type=int, default=500)
    p.add_argument("--sigma", type=float, nargs="*", default=[1.0, 2.0, 4.0])
    p.add_argument("--out", default="runs/geometry_floor.json")
    args = p.parse_args()
    cfg = Config()
    root = Path(args.root).expanduser()
    results = {}
    for name in [cfg.data.train] + cfg.data.test:
        d = root / name
        if not d.exists():
            print(f"skip {name}"); continue
        ds = DreamDataset(d, cfg.keypoint_names, (cfg.data.image_height, cfg.data.image_width))
        kp = ds.index.keypoints
        sel = np.linspace(0, len(kp) - 1, min(args.frames, len(kp))).round().astype(int)
        mean_kp = kp.reshape(-1, 3).mean(0)
        along, lateral = ray_decomposition(np.broadcast_to(mean_kp, kp.shape), kp)
        bones = bone_lengths(kp)
        r = {
            "frames": len(kp),
            "focal_px_raw": float(ds.index.intrinsics[0, 0]),
            "focal_px_net_input": float(ds.K[0, 0]),
            "keypoint_std_m": kp.reshape(-1, 3).std(0).round(4).tolist(),
            "mean_depth_m": float(kp[..., 2].mean()),
            "mean_predictor_abs_axis_mm": (np.abs(kp - mean_kp).mean((0, 1)) * 1000).round(1).tolist(),
            "mean_predictor_depth_vs_lateral_mm": [float(np.abs(along).mean() * 1000), float(lateral.mean() * 1000)],
            "bone_length_mean_mm": (bones.mean(0) * 1000).round(1).tolist(),
            "bone_length_std_mm": (bones.std(0) * 1000).round(2).tolist(),
            "pnp_floor_net_input": [rigid_pnp_depth_amplification(kp[sel], ds.K.numpy().astype(np.float64), s)
                                    for s in args.sigma],
        }
        results[name] = r
        print(name, json.dumps(r))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
