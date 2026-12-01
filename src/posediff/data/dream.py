"""DREAM (NDDS-format) robot keypoint dataset.

Each frame is `<id>.rgb.jpg` (or `.png`) plus `<id>.json`, with one `_camera_settings.json` per
directory. Keypoint 3D locations are in the camera optical frame: metres for the real sets,
centimetres for the synthetic sets. Everything here is converted to metres.

The first time a directory is used, its annotations are parsed into `<dir>/.posediff_index.npz`
so that later runs start instantly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.v2.functional as TF
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class FrameIndex:
    image_paths: list[str]
    keypoints: np.ndarray    # (N, K, 3) metres, camera frame
    projections: np.ndarray  # (N, K, 2) pixels in the raw image
    intrinsics: np.ndarray   # (3, 3) raw image
    raw_size: tuple[int, int]  # (width, height)


def _read_intrinsics(directory: Path) -> tuple[np.ndarray, tuple[int, int]]:
    with open(directory / "_camera_settings.json") as f:
        cam = json.load(f)["camera_settings"][0]
    s = cam["intrinsic_settings"]
    K = np.array([[s["fx"], 0.0, s["cx"]], [0.0, s["fy"], s["cy"]], [0.0, 0.0, 1.0]])
    size = cam["captured_image_size"]
    return K, (int(size["width"]), int(size["height"]))


def build_index(directory: Path, keypoint_names: list[str]) -> FrameIndex:
    cache = directory / ".posediff_index.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["names"]) == keypoint_names:
            return FrameIndex(list(z["paths"]), z["keypoints"], z["projections"], z["K"],
                              tuple(int(v) for v in z["raw_size"]))

    K, raw_size = _read_intrinsics(directory)
    # Synthetic NDDS data is in centimetres; the real captures are in metres.
    scale = 0.01 if "synth" in directory.name else 1.0
    paths, kps, projs = [], [], []
    for jpath in sorted(directory.glob("*.json")):
        if jpath.name.startswith("_"):
            continue
        stem = jpath.name[: -len(".json")]
        image = next((directory / f"{stem}.rgb{ext}" for ext in (".jpg", ".png")
                      if (directory / f"{stem}.rgb{ext}").exists()), None)
        if image is None:
            continue
        with open(jpath) as f:
            frame = json.load(f)
        by_name = {kp["name"]: kp for kp in frame["objects"][0]["keypoints"]}
        try:
            kps.append([by_name[n]["location"] for n in keypoint_names])
            projs.append([by_name[n]["projected_location"] for n in keypoint_names])
        except KeyError:
            continue
        paths.append(image.name)

    index = FrameIndex(paths, np.asarray(kps, np.float64) * scale,
                       np.asarray(projs, np.float64), K, raw_size)
    try:
        np.savez(cache, paths=np.array(paths), keypoints=index.keypoints,
                 projections=index.projections, K=K, raw_size=np.array(raw_size),
                 names=np.array(keypoint_names))
    except OSError:
        pass  # read-only dataset directory; just re-parse next time
    return index


def letterbox_transform(raw_size: tuple[int, int], out_hw: tuple[int, int]):
    """Scale to fit `out_hw` preserving aspect ratio, pad the rest. Returns (scale, pad_x, pad_y)."""
    w, h = raw_size
    oh, ow = out_hw
    s = min(ow / w, oh / h)
    nw, nh = round(w * s), round(h * s)
    return s, (ow - nw) // 2, (oh - nh) // 2, (nw, nh)


class DreamDataset(Dataset):
    """Returns the resized image, 3D keypoints (metres), the effective intrinsics of the network
    input, and 2D projections in network-input pixels."""

    def __init__(self, directory: str | Path, keypoint_names: list[str], image_hw=(240, 320),
                 color_jitter: float = 0.0, indices: np.ndarray | None = None):
        self.directory = Path(directory).expanduser()
        self.index = build_index(self.directory, keypoint_names)
        self.image_hw = tuple(image_hw)
        self.indices = np.arange(len(self.index.image_paths)) if indices is None else indices

        s, px, py, self.resized_wh = letterbox_transform(self.index.raw_size, self.image_hw)
        self.pad = (px, py)
        K = self.index.intrinsics.copy()
        K[0, 0] *= s; K[1, 1] *= s
        K[0, 2] = K[0, 2] * s + px
        K[1, 2] = K[1, 2] * s + py
        self.K = torch.tensor(K, dtype=torch.float32)
        self.proj_scale, self.proj_offset = s, np.array([px, py])

        self.jitter = v2.ColorJitter(color_jitter, color_jitter, color_jitter, color_jitter / 4) \
            if color_jitter > 0 else None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        j = int(self.indices[i])
        img = Image.open(self.directory / self.index.image_paths[j]).convert("RGB")
        if img.size != self.index.raw_size:
            raise ValueError(f"{self.index.image_paths[j]} has size {img.size}, expected {self.index.raw_size}")
        img = TF.to_image(img)
        img = TF.resize(img, [self.resized_wh[1], self.resized_wh[0]], antialias=True)
        oh, ow = self.image_hw
        px, py = self.pad
        img = TF.pad(img, [px, py, ow - self.resized_wh[0] - px, oh - self.resized_wh[1] - py])
        img = TF.to_dtype(img, torch.float32, scale=True)
        if self.jitter is not None:
            img = self.jitter(img)
        img = TF.normalize(img, IMAGENET_MEAN, IMAGENET_STD)
        return {
            "image": img,
            "keypoints": torch.tensor(self.index.keypoints[j], dtype=torch.float32),
            "projections": torch.tensor(self.index.projections[j] * self.proj_scale + self.proj_offset,
                                        dtype=torch.float32),
            "K": self.K,
            "frame": j,
        }


def split_indices(n: int, val_fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(round(n * val_fraction))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def target_stats(keypoints: np.ndarray, mode: str = "isotropic") -> tuple[np.ndarray, np.ndarray]:
    """Mean/std used to standardize 3D targets (see DataConfig.target_norm)."""
    flat = keypoints.reshape(-1, 3)
    mean, std = flat.mean(0), flat.std(0)
    if mode == "isotropic":
        std = np.full(3, np.sqrt((std ** 2).mean()))
    elif mode != "axis":
        raise ValueError(f"unknown target_norm {mode}")
    return mean, std
