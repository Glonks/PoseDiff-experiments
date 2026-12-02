import json
import torch
import pytest
import numpy as np

from PIL import Image
from pathlib import Path
from omegaconf import OmegaConf
from hydra import compose, initialize_config_dir

from posediff.models import PoseDiff
from posediff.datasets import DreamDataset
from posediff.models.components import DDPM
from posediff.config import Config, EncoderConfig, HeadConfig, DataConfig, register_configs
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
def test_model_shapes(pooling: str, kind: str):
    config = Config(
        data=DataConfig(image_height=64, image_width=96),
        encoder=EncoderConfig(backbone='resnet18', pretrained=False, pooling=pooling),  # type: ignore
        head=HeadConfig(kind=kind, num_timesteps=5)  # type: ignore
    )
    model = PoseDiff(config, np.zeros(3), np.ones(3))

    image = torch.randn(2, 3, 64, 96)
    keypoints = torch.randn(2, 7, 3)

    model.compute_loss(image, keypoints).backward()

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
    model = PoseDiff(config, np.zeros(3), np.ones(3))

    image = torch.randn(2, 3, 56, 84)

    assert model.encoder.trunk(image).shape == (2, 32, 4, 6)

    model.compute_loss(image, torch.randn(2, 7, 3)).backward()


def test_dino_last_blocks_train_and_the_rest_stays_frozen():
    config = Config(
        data=DataConfig(image_height=56, image_width=84),
        encoder=EncoderConfig(backbone='dinov2_vitb14_reg', pretrained=False, trainable_blocks=1)
    )
    model = PoseDiff(config, np.zeros(3), np.ones(3))
    dino = model.encoder.trunk.model

    model.compute_loss(torch.randn(2, 3, 56, 84), torch.randn(2, 7, 3)).backward()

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
