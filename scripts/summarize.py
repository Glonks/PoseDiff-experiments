"""Collect every run's evaluation into one table, with the depth diagnostics.

    python scripts/summarize.py runs [--floor runs/geometry_floor.json] [--out runs/summary.md]

z_excess = (model median depth error / model median lateral error) / (rigid-PnP floor ratio).
Near 1: the model's depth is as good as its own 2D accuracy allows for a known rigid shape.
Well above 1: depth is worse than geometry demands, so the model is not using morphology/scale cues.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from posediff.metrics import add_per_sample, auc, bone_lengths, optimal_ray_scale, project, ray_decomposition

COLUMNS = ["run", "set", "ADD", "AUC", "|x|", "|y|", "|z|", "depth_med", "lat_med", "d/l", "floor", "z_excess",
           "reproj_px", "scale*", "ADD@scale*", "bone_err"]


def row(run: str, set_name: str, z, floor: dict) -> dict:
    pred, gt, K = z["pred"][:, 0].astype(np.float64), z["gt"].astype(np.float64), z["K"]
    add = add_per_sample(pred, gt)
    along, lateral = ray_decomposition(pred, gt)
    d, l = np.median(np.abs(along)), np.median(lateral)
    s = optimal_ray_scale(pred, gt)
    fr = floor.get(set_name, {}).get("pnp_floor_net_input", [{}])[0].get("depth_over_lateral", np.nan)
    ax = np.abs(pred - gt).mean((0, 1)) * 1000
    return {
        "run": run, "set": set_name.split("/")[-1],
        "ADD": add.mean() * 1000, "AUC": auc(add),
        "|x|": ax[0], "|y|": ax[1], "|z|": ax[2],
        "depth_med": d * 1000, "lat_med": l * 1000, "d/l": d / l, "floor": fr, "z_excess": (d / l) / fr,
        "reproj_px": np.linalg.norm(project(pred, K) - project(gt, K), axis=-1).mean(),
        "scale*": np.median(s),
        "ADD@scale*": add_per_sample(s[:, None, None] * pred, gt).mean() * 1000,
        "bone_err": np.abs(bone_lengths(pred) - bone_lengths(gt)).mean() * 1000,
    }


def fmt(v) -> str:
    if isinstance(v, str):
        return v
    return f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", default="runs", nargs="?")
    p.add_argument("--floor", default="runs/geometry_floor.json")
    p.add_argument("--out", default="runs/summary.md")
    args = p.parse_args()
    floor = json.load(open(args.floor)) if Path(args.floor).exists() else {}
    rows = []
    for npz in sorted(Path(args.runs).glob("*/eval/*.npz")):
        set_name = npz.stem.replace("__", "/")
        rows.append(row(npz.parent.parent.name, set_name, np.load(npz), floor))
    rows.sort(key=lambda r: (r["set"], r["run"]))
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(fmt(r[c]) for c in COLUMNS) + " |" for r in rows]
    text = "\n".join(lines)
    print(text)
    Path(args.out).write_text(text + "\n")
    json.dump(rows, open(Path(args.out).with_suffix(".json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
