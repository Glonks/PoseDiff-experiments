from enum import Enum
from typing import Optional
from dataclasses import dataclass, field
from hydra.core.config_store import ConfigStore

# Typed schema for the Hydra configs in configs/: the YAML files only set values, and a missing or
# misspelled key, or a value of the wrong type, fails when the config is composed


class Pooling(str, Enum):
    gap       = 'gap'        # global average pooling (the paper)
    flatten   = 'flatten'    # keep the grid, reduce channels, flatten
    attention = 'attention'  # one learned query per keypoint over grid tokens with a 2D position encoding


class HeadKind(str, Enum):
    diffusion  = 'diffusion'
    regression = 'regression'


class PoseOutput(str, Enum):
    keypoints  = 'keypoints'   # 3 free coordinates per keypoint in the camera frame (the paper)
    kinematics = 'kinematics'  # joint angles and base pose; keypoints by forward kinematics, so the arm is always valid


class TargetNorm(str, Enum):
    isotropic = 'isotropic'  # per-axis mean and one shared std, so metres weigh the same on every axis
    axis      = 'axis'       # per-axis std, which re-weights the loss per axis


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
    root:                      str           = '~/data/dream'
    train_set:                 str           = 'synthetic/panda_synth_train_dr'
    test_sets:                 list[str]     = field(default_factory=lambda: list(TEST_SETS))
    # synthetic DR frames are independent renders, so a random hold-out is a valid validation set
    val_fraction:              float         = 0.02
    image_height:              int           = 240
    image_width:               int           = 320
    color_jitter:              float         = 0.2
    # black out all but a centred window, as a narrower real camera resampled into the training camera
    # (evaluate.py --canonical-camera) looks; zoom 2.2 covers fx up to 700 px against the training 320 px
    camera_window_probability: float         = 0.0
    camera_window_max_zoom:    float         = 2.2
    target_norm:               TargetNorm    = TargetNorm.isotropic
    num_workers:               int           = 10
    max_train_frames:          Optional[int] = None


@dataclass
class EncoderConfig:
    backbone:         str     = 'resnet50'  # torchvision resnet*, or dinov2_vit{s,b,l}14_reg
    pretrained:       bool    = True
    freeze:           bool    = True
    # with freeze, still train the last N transformer blocks and the final norm (DINO trunks only)
    trainable_blocks: int     = 0
    pooling:          Pooling = Pooling.gap
    flatten_channels: int     = 64
    attention_dim:    int     = 256
    num_heads:        int     = 8


@dataclass
class HeadConfig:
    kind:                 HeadKind        = HeadKind.diffusion
    output:               PoseOutput      = PoseOutput.keypoints
    condition_dim:        int             = 512
    timestep_dim:         int             = 128
    hidden_dims:          list[int]       = field(default_factory=lambda: [128, 256, 512])
    num_timesteps:        int             = 100
    # targets are standardized, so this is in units of std
    clip_x0:              Optional[float] = 5.0
    # noisy copies per image per step, cheap because the head is tiny next to the backbone
    noise_samples:        int             = 4
    # extra loss on the keypoints of the predicted pose (after forward kinematics for a kinematic output)
    keypoint_loss_weight: float           = 0.0
    keypoint_loss_scale:  float           = 0.1  # metres per unit of keypoint loss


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


def register_configs():
    config_store = ConfigStore.instance()

    config_store.store(name='schema', node=Config)
