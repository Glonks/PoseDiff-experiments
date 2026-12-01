"""Typed experiment configuration, loaded from YAML with dotted command-line overrides."""
from __future__ import annotations

import ast
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    root: str = "~/data/dream"
    train: str = "synthetic/panda_synth_train_dr"
    # Synthetic DR frames are independent renders, so a random hold-out is a valid validation set.
    val_fraction: float = 0.02
    test: list[str] = field(default_factory=lambda: [
        "synthetic/panda_synth_test_dr",
        "synthetic/panda_synth_test_photo",
        "real/panda-3cam_realsense",
        "real/panda-3cam_azure",
        "real/panda-3cam_kinect360",
        "real/panda-orb",
    ])
    image_height: int = 240
    image_width: int = 320
    color_jitter: float = 0.2
    # How 3D targets are standardized. isotropic: per-axis mean, one shared std (keeps metres
    # comparable across axes in the loss). axis: per-axis std (re-weights the loss per axis).
    target_norm: str = "isotropic"
    num_workers: int = 10
    max_train_frames: int | None = None  # for smoke tests


@dataclass
class EncoderConfig:
    backbone: str = "resnet50"
    pretrained: bool = True
    freeze: bool = True
    # gap: global average pooling (the paper). flatten: keep the grid, project channels, flatten.
    # attn: one learned query per keypoint cross-attends over grid tokens with 2D positional encoding.
    pooling: str = "gap"
    flatten_channels: int = 64
    attn_dim: int = 256
    attn_heads: int = 8


@dataclass
class HeadConfig:
    kind: str = "diffusion"  # diffusion | regression
    condition_dim: int = 512
    timestep_dim: int = 128
    unet_hidden: list[int] = field(default_factory=lambda: [128, 256, 512])
    timesteps: int = 100
    clip_x0: float | None = 5.0  # targets are standardized, so this is in units of std
    noise_samples: int = 4  # diffusion: noisy copies per image per step (head is cheap)


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-4
    backbone_lr: float = 3e-5
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    amp: bool = True
    eval_every: int = 1
    val_samples: int = 2000
    seed: int = 0


@dataclass
class Config:
    name: str = "debug"
    out_dir: str = "runs"
    num_keypoints: int = 7
    keypoint_names: list[str] = field(default_factory=lambda: [
        "panda_link0", "panda_link2", "panda_link3", "panda_link4",
        "panda_link6", "panda_link7", "panda_hand",
    ])
    data: DataConfig = field(default_factory=DataConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    head: HeadConfig = field(default_factory=HeadConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir).expanduser() / self.name


def _from_dict(cls, values: dict[str, Any]):
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for key, value in values.items():
        if key not in fields:
            raise KeyError(f"unknown config key {cls.__name__}.{key}")
        sub = fields[key].type
        sub_cls = globals().get(sub) if isinstance(sub, str) else sub
        if dataclasses.is_dataclass(sub_cls) and isinstance(value, dict):
            value = _from_dict(sub_cls, value)
        kwargs[key] = value
    return cls(**kwargs)


def _set_dotted(tree: dict, dotted: str, raw: str) -> None:
    try:
        value = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        value = raw
    *parents, leaf = dotted.split(".")
    for p in parents:
        tree = tree.setdefault(p, {})
    tree[leaf] = value


def load_config(paths: list[str] | None = None, overrides: list[str] | None = None) -> Config:
    """Merge YAML files left to right, then apply `a.b=value` overrides."""
    tree: dict = {}
    for path in paths or []:
        with open(path) as f:
            _deep_update(tree, yaml.safe_load(f) or {})
    for item in overrides or []:
        key, _, raw = item.partition("=")
        _set_dotted(tree, key, raw)
    return _from_dict(Config, tree)


def _deep_update(base: dict, new: dict) -> None:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


def config_from_dict(values: dict) -> Config:
    return _from_dict(Config, values)


def to_dict(config: Config) -> dict:
    return dataclasses.asdict(config)
