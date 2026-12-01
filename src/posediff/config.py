from pathlib import Path
from typing import Literal, Optional
from dataclasses import dataclass, field


KEYPOINT_NAMES = [
    'panda_link0',
    'panda_link2',
    'panda_link3',
    'panda_link4',
    'panda_link6',
    'panda_link7',
    'panda_hand',
]

TEST_SETS = [
    'synthetic/panda_synth_test_dr',
    'synthetic/panda_synth_test_photo',
    'real/panda-3cam_realsense',
    'real/panda-3cam_azure',
    'real/panda-3cam_kinect360',
    'real/panda-orb',
]


@dataclass
class DataConfig:
    root:             str                          = '~/data/dream'
    train_set:        str                          = 'synthetic/panda_synth_train_dr'
    test_sets:        list[str]                    = field(default_factory=lambda: list(TEST_SETS))
    # synthetic DR frames are independent renders, so a random hold-out is a valid validation set
    val_fraction:     float                        = 0.02
    image_height:     int                          = 240
    image_width:      int                          = 320
    color_jitter:     float                        = 0.2
    # isotropic: per-axis mean and one shared std, so metres weigh the same on every axis in the loss
    # axis: per-axis std, which re-weights the loss per axis
    target_norm:      Literal['isotropic', 'axis'] = 'isotropic'
    num_workers:      int                          = 10
    max_train_frames: Optional[int]                = None


@dataclass
class EncoderConfig:
    backbone:         str                                    = 'resnet50'
    pretrained:       bool                                   = True
    freeze:           bool                                   = True
    # gap: global average pooling (the paper)
    # flatten: keep the grid, reduce channels, flatten
    # attention: one learned query per keypoint over grid tokens with a 2D position encoding
    pooling:          Literal['gap', 'flatten', 'attention'] = 'gap'
    flatten_channels: int                                    = 64
    attention_dim:    int                                    = 256
    num_heads:        int                                    = 8


@dataclass
class HeadConfig:
    kind:          Literal['diffusion', 'regression'] = 'diffusion'
    condition_dim: int                                = 512
    timestep_dim:  int                                = 128
    hidden_dims:   list[int]                          = field(default_factory=lambda: [128, 256, 512])
    num_timesteps: int                                = 100
    # targets are standardized, so this is in units of std
    clip_x0:       Optional[float]                    = 5.0
    # noisy copies per image per step, cheap because the head is tiny next to the backbone
    noise_samples: int                                = 4


@dataclass
class TrainConfig:
    num_epochs:             int   = 8
    batch_size:             int   = 64
    learning_rate:          float = 3e-4
    backbone_learning_rate: float = 3e-5
    weight_decay:           float = 1e-4
    warmup_steps:           int   = 500
    amp:                    bool  = True
    eval_every:             int   = 1
    val_samples:            int   = 2000
    seed:                   int   = 0


@dataclass
class Config:
    name:           str           = 'debug'
    out_dir:        str           = 'runs'
    keypoint_names: list[str]     = field(default_factory=lambda: list(KEYPOINT_NAMES))
    data:           DataConfig    = field(default_factory=DataConfig)
    encoder:        EncoderConfig = field(default_factory=EncoderConfig)
    head:           HeadConfig    = field(default_factory=HeadConfig)
    train:          TrainConfig   = field(default_factory=TrainConfig)

    @property
    def num_keypoints(self) -> int:
        return len(self.keypoint_names)

    @property
    def run_dir(self) -> Path:
        return Path(self.out_dir).expanduser() / self.name


def _experiment(name: str, pooling: str, freeze: bool, kind: str) -> tuple[str, Config]:
    description = (
        f'{"frozen" if freeze else "fine-tuned"} ResNet-50, '
        f'{pooling} pooling, {kind} head'
    )

    config = Config(
        name=name,
        encoder=EncoderConfig(pooling=pooling, freeze=freeze),  # type: ignore
        head=HeadConfig(kind=kind)  # type: ignore
    )

    return description, config


# every experiment changes one factor on the same ResNet-50 feature map
EXPERIMENTS = {
    'gap_frozen_diff':       _experiment('gap_frozen_diff', 'gap', True, 'diffusion'),  # the paper
    'gap_ft_diff':           _experiment('gap_ft_diff', 'gap', False, 'diffusion'),
    'attention_frozen_diff': _experiment('attention_frozen_diff', 'attention', True, 'diffusion'),
    'attention_ft_diff':     _experiment('attention_ft_diff', 'attention', False, 'diffusion'),
    'flatten_ft_diff':       _experiment('flatten_ft_diff', 'flatten', False, 'diffusion'),
    'gap_ft_reg':            _experiment('gap_ft_reg', 'gap', False, 'regression'),
    'attention_ft_reg':      _experiment('attention_ft_reg', 'attention', False, 'regression'),
}
