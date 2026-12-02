import json
import torch
import pytest
import numpy as np

from PIL import Image
from pathlib import Path
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir

from posediff.models import PoseDiff
from posediff.evaluate import wrap_angle
from posediff.datasets import DreamDataset
from posediff.models.components import DDPM, KinematicOutput
from posediff.kinematics import PandaKinematics, rotation_from_6d, rotation_angle
from posediff.config import Config, EncoderConfig, HeadConfig, DataConfig, KEYPOINT_NAMES, register_configs
from posediff.metrics import (
    project,
    evaluate,
    bone_lengths,
    area_under_curve,
    average_distance,
    ray_decomposition,
    optimal_ray_scale
)


CONFIG_DIR = Path(__file__).resolve().parents[1] / 'configs'
EXPERIMENT_NAMES = sorted(path.stem for path in (CONFIG_DIR / 'experiment').glob('*.yaml'))

register_configs()

INTRINSICS = np.array([
    [300.0, 0.0, 160.0],
    [0.0, 300.0, 120.0],
    [0.0, 0.0, 1.0],
])


def random_skeletons(num_frames: int = 4, seed: int = 0) -> np.ndarray:
    generator = np.random.default_rng(seed)

    return generator.normal(0, 0.2, (num_frames, 7, 3)) + np.array([0.0, 0.0, 1.2])


def test_ddpm_add_noise_inverts_to_x0():
    ddpm = DDPM(100)

    x0 = torch.randn(8, 21)
    noise = torch.randn(8, 21)
    timesteps = torch.randint(0, 100, (8,))

    noisy_input = ddpm.add_noise(x0, timesteps, noise)

    torch.testing.assert_close(ddpm.predict_x0(noisy_input, timesteps, noise), x0, atol=1e-3, rtol=1e-3)


def test_ddpm_sampler_with_oracle_recovers_target():
    ddpm = DDPM(100)
    target = torch.randn(4, 21)

    # the exact noise for a fixed target, so the reverse process must land on it
    def oracle(noisy_input, timesteps):
        return (
            (noisy_input - ddpm.sqrt_alphas_cumprod[timesteps][:, None] * target) /
            ddpm.sqrt_one_minus_alphas_cumprod[timesteps][:, None]
        )

    sample = ddpm.sample(oracle, target.shape, 'cpu', torch.Generator().manual_seed(0))

    torch.testing.assert_close(sample, target, atol=1e-3, rtol=1e-3)


def test_ray_scale_keeps_projection_and_is_recovered():
    ground_truth = random_skeletons()
    prediction = 1.3 * ground_truth

    np.testing.assert_allclose(project(prediction, INTRINSICS), project(ground_truth, INTRINSICS), atol=1e-9)
    np.testing.assert_allclose(optimal_ray_scale(prediction, ground_truth), 1 / 1.3, rtol=1e-9)

    metrics = evaluate(prediction, ground_truth, INTRINSICS)

    assert metrics['reprojection_median_px'] < 1e-6
    assert metrics['add_after_scale_mm'] < 1e-6


def test_ray_decomposition_of_pure_depth_error():
    ground_truth = random_skeletons()
    rays = ground_truth / np.linalg.norm(ground_truth, axis=-1, keepdims=True)

    depth_errors, lateral_errors = ray_decomposition(ground_truth + 0.05 * rays, ground_truth)

    np.testing.assert_allclose(depth_errors, 0.05, atol=1e-12)
    np.testing.assert_allclose(lateral_errors, 0.0, atol=1e-12)


def test_distance_metrics():
    ground_truth = random_skeletons()

    assert area_under_curve(average_distance(ground_truth, ground_truth)) == pytest.approx(1.0, abs=2e-3)
    assert average_distance(ground_truth + np.array([0.01, 0.0, 0.0]), ground_truth) == pytest.approx(0.01)
    assert bone_lengths(ground_truth).shape == (4, 6)


@pytest.mark.parametrize('pooling', ['gap', 'flatten', 'attention'])
@pytest.mark.parametrize('kind', ['diffusion', 'regression'])
@pytest.mark.parametrize('output', ['keypoints', 'kinematics'])
def test_model_shapes(pooling: str, kind: str, output: str):
    config = Config(
        data=DataConfig(image_height=64, image_width=96),
        encoder=EncoderConfig(backbone='resnet18', pretrained=False, pooling=pooling),  # type: ignore
        head=HeadConfig(kind=kind, output=output, num_timesteps=5)  # type: ignore
    )
    target_dim = 21 if output == 'keypoints' else 16
    model = PoseDiff(config, np.zeros(target_dim), np.ones(target_dim))

    image = torch.randn(2, 3, 64, 96)
    keypoints = random_skeletons(num_frames=2).astype(np.float32)

    model.compute_loss(image, torch.as_tensor(keypoints), torch.randn(2, 7)).backward()

    model.config.head.keypoint_loss_weight = 1.0
    model.compute_loss(image, torch.as_tensor(keypoints), torch.randn(2, 7)).backward()

    model.eval()
    prediction = model.predict(model.features(image), num_samples=3)

    assert prediction.shape == (2, 3, 7, 3)


@pytest.mark.parametrize('pooling', ['gap', 'flatten', 'attention'])
def test_dino_trunk_shapes(pooling: str):
    config = Config(
        data=DataConfig(image_height=56, image_width=84),
        encoder=EncoderConfig(backbone='dinov2_vitb14_reg', pretrained=False, pooling=pooling),  # type: ignore
        head=HeadConfig(num_timesteps=5)
    )
    model = PoseDiff(config, np.zeros(21), np.ones(21))

    image = torch.randn(2, 3, 56, 84)

    assert model.encoder.trunk(image).shape == (2, 32, 4, 6)

    model.compute_loss(image, torch.randn(2, 7, 3), torch.randn(2, 7)).backward()


def test_dino_last_blocks_train_and_the_rest_stays_frozen():
    config = Config(
        data=DataConfig(image_height=56, image_width=84),
        encoder=EncoderConfig(backbone='dinov2_vitb14_reg', pretrained=False, trainable_blocks=1)
    )
    model = PoseDiff(config, np.zeros(21), np.ones(21))
    dino = model.encoder.trunk.model

    model.compute_loss(torch.randn(2, 3, 56, 84), torch.randn(2, 7, 3), torch.randn(2, 7)).backward()

    assert all(parameter.grad is not None for parameter in dino.encoder.layer[-1].parameters())
    assert all(parameter.grad is None for parameter in dino.embeddings.parameters())


@pytest.mark.parametrize('experiment', EXPERIMENT_NAMES)
def test_experiment_configs_compose(experiment: str):
    with initialize_config_dir(version_base='1.3', config_dir=str(CONFIG_DIR)):
        dict_config = compose('train', overrides=[f'experiment={experiment}'])

    config = OmegaConf.to_object(dict_config)

    assert isinstance(config, Config)
    assert config.name == experiment
    assert config.encoder.pooling.value == experiment.split('_')[0]
    assert config.encoder.freeze == ('_frozen_' in experiment)
    assert config.head.kind.value == ('regression' if experiment.endswith('_reg') else 'diffusion')
    assert config.head.output.value == ('kinematics' if '_kin_' in experiment else 'keypoints')


@pytest.mark.parametrize('override', ['encoder.pooling=atention', 'encoder.poolng=gap', 'train.num_epochs=many'])
def test_invalid_config_is_rejected(override: str):
    with initialize_config_dir(version_base='1.3', config_dir=str(CONFIG_DIR)):
        with pytest.raises(Exception):
            OmegaConf.to_object(compose('train', overrides=[override]))


def write_fake_capture(directory: Path, raw_intrinsics: np.ndarray, keypoints: np.ndarray):
    """A one-frame NDDS capture with a 640 x 480 camera"""
    camera_settings = {
        'camera_settings': [{
            'intrinsic_settings': {
                'fx': raw_intrinsics[0, 0],
                'fy': raw_intrinsics[1, 1],
                'cx': raw_intrinsics[0, 2],
                'cy': raw_intrinsics[1, 2],
            },
            'captured_image_size': {'width': 640, 'height': 480},
        }],
    }
    annotation = {
        'sim_state': {
            'joints': [{'name': f'panda_joint{index}', 'position': 0.1 * index} for index in range(1, 8)],
        },
        'objects': [{
            'keypoints': [
                {
                    'name':               f'keypoint_{index}',
                    'location':           location.tolist(),
                    'projected_location': projection.tolist(),
                }
                for index, (location, projection)
                in enumerate(zip(keypoints, project(keypoints, raw_intrinsics)))
            ],
        }],
    }

    (directory / '_camera_settings.json').write_text(json.dumps(camera_settings))
    (directory / '000000.json').write_text(json.dumps(annotation))
    Image.new('RGB', (640, 480), (255, 255, 255)).save(directory / '000000.rgb.png')


@pytest.mark.parametrize('target_focal', [None, 160.0, 400.0])
def test_resampling_keeps_projections_consistent(tmp_path: Path, target_focal: float | None):
    raw_intrinsics = np.array([
        [615.5, 0.0, 328.3],
        [0.0, 615.2, 251.8],
        [0.0, 0.0, 1.0],
    ])
    keypoints = random_skeletons(num_frames=1)[0]
    write_fake_capture(tmp_path, raw_intrinsics, keypoints)

    target_intrinsics = (
        None
        if target_focal is None
        else np.array([
            [target_focal, 0.0, 160.0],
            [0.0, target_focal, 120.0],
            [0.0, 0.0, 1.0],
        ])
    )
    dataset = DreamDataset(
        tmp_path,
        [f'keypoint_{index}' for index in range(7)],
        (240, 320),
        target_intrinsics=target_intrinsics
    )
    sample = dataset[0]

    # projections stay consistent with the intrinsics of the network input
    np.testing.assert_allclose(
        sample['projections'].numpy(),
        project(keypoints, sample['intrinsics'].numpy().astype(np.float64)),
        atol=1e-3
    )
    assert sample['image'].shape == (3, 240, 320)

    if target_intrinsics is not None:
        # within half a pixel of the requested camera (offsets are rounded to whole pixels)
        np.testing.assert_allclose(sample['intrinsics'].numpy(), target_intrinsics, atol=0.5)

        # a shorter focal shrinks the white image inside a black border, a longer one fills the input
        white_fraction = (sample['image'][0] > 0).float().mean().item()
        assert white_fraction < 0.5 if target_focal == 160.0 else white_fraction == 1.0


def test_camera_window_keeps_a_centred_window_and_the_labels(tmp_path: Path):
    raw_intrinsics = np.array([
        [320.0, 0.0, 320.0],
        [0.0, 320.0, 240.0],
        [0.0, 0.0, 1.0],
    ])
    keypoints = random_skeletons(num_frames=1)[0]
    write_fake_capture(tmp_path, raw_intrinsics, keypoints)

    keypoint_names = [f'keypoint_{index}' for index in range(7)]
    plain_sample = DreamDataset(tmp_path, keypoint_names, (240, 320))[0]
    windowed_sample = DreamDataset(tmp_path, keypoint_names, (240, 320), camera_window_probability=1.0)[0]

    # the image is white, so the visible fraction is the window's area: between (1 / 2.2)^2 and 1
    visible = windowed_sample['image'][0] > 0  # height, width
    assert 1 / 2.2 ** 2 - 0.05 < visible.float().mean().item() < 1.0

    # the window contains the principal point
    assert visible[120, 160]

    assert torch.equal(windowed_sample['keypoints'], plain_sample['keypoints'])
    assert torch.equal(windowed_sample['intrinsics'], plain_sample['intrinsics'])


# realsense frame 000000 of DREAM's panda-3cam_realsense: joint angles and camera-frame keypoints
REAL_FRAME_JOINT_ANGLES = [0.020021, -0.963938, -0.067005, -2.798416, -0.047003, 1.928923, 0.913209]
REAL_FRAME_KEYPOINTS = [
    [0.197873, 0.43385, 1.398653],
    [0.179715, 0.108444, 1.330312],
    [0.380984, -0.109896, 1.438359],
    [0.335921, -0.169086, 1.402692],
    [0.010271, -0.086852, 1.199095],
    [-0.062766, -0.080975, 1.15036],
    [-0.06468, 0.02486, 1.165993],
]


def test_forward_kinematics_matches_dream():
    output = KinematicOutput(KEYPOINT_NAMES)
    joint_angles = torch.tensor([REAL_FRAME_JOINT_ANGLES])
    keypoints = torch.tensor([REAL_FRAME_KEYPOINTS])

    # the rigid fit of the forward kinematics reproduces the annotation to well under a millimetre
    reconstruction = output.decode(output.encode(keypoints, joint_angles))

    torch.testing.assert_close(reconstruction, keypoints, atol=1e-4, rtol=0)


def test_kinematic_output_round_trip():
    output = KinematicOutput(KEYPOINT_NAMES)
    generator = torch.Generator().manual_seed(0)

    joint_angles = torch.rand(8, 7, generator=generator) * 2 - 1
    rotation = rotation_from_6d(torch.randn(8, 6, generator=generator))
    translation = torch.randn(8, 3, generator=generator) + torch.tensor([0.0, 0.0, 1.5])

    keypoints = PandaKinematics(KEYPOINT_NAMES)(joint_angles) @ rotation.transpose(1, 2) + translation[:, None]

    vectors = output.encode(keypoints, joint_angles)
    recovered_angles, recovered_rotation, recovered_translation = output.split(vectors)

    torch.testing.assert_close(recovered_angles, joint_angles)
    torch.testing.assert_close(recovered_translation, translation, atol=1e-5, rtol=0)
    assert rotation_angle(recovered_rotation, rotation).max() < 1e-3

    mean, std = output.statistics(keypoints.numpy(), joint_angles.numpy(), 'isotropic')
    assert mean.shape == std.shape == (16,)


def test_wrap_angle_treats_a_full_turn_as_no_error():
    angles = np.array([0.1, 2 * np.pi + 0.1, -2 * np.pi - 0.1, np.pi - 0.1])

    np.testing.assert_allclose(wrap_angle(angles), [0.1, 0.1, -0.1, np.pi - 0.1])
