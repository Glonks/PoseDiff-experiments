import numpy as np
import pytest
import torch

from posediff.config import load_config
from posediff.metrics import (add_per_sample, auc, bone_lengths, evaluate, optimal_ray_scale, project,
                              ray_decomposition)
from posediff.models.diffusion import DDPM
from posediff.models.posediff import PoseDiff

K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])


def _skeleton(n=4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.2, (n, 7, 3)) + np.array([0, 0, 1.2])


def test_ddpm_q_sample_and_x0_inverse():
    d = DDPM(100)
    x0 = torch.randn(8, 21)
    noise = torch.randn(8, 21)
    t = torch.randint(0, 100, (8,))
    x_t = d.q_sample(x0, t, noise)
    torch.testing.assert_close(d.predict_x0(x_t, t, noise), x0, atol=1e-3, rtol=1e-3)


def test_ddpm_sampler_with_oracle_recovers_target():
    """With the exact epsilon for a fixed target, the reverse process must land on the target."""
    d = DDPM(100)
    target = torch.randn(4, 21)

    def oracle(x_t, t):
        a = d.sqrt_ac[t][:, None]
        return (x_t - a * target) / d.sqrt_one_minus_ac[t][:, None]

    out = d.sample(oracle, target.shape, "cpu", torch.Generator().manual_seed(0))
    torch.testing.assert_close(out, target, atol=1e-3, rtol=1e-3)


def test_ray_scale_leaves_projection_unchanged_and_is_recovered():
    gt = _skeleton()
    pred = gt * 1.3
    np.testing.assert_allclose(project(pred, K), project(gt, K), atol=1e-9)
    np.testing.assert_allclose(optimal_ray_scale(pred, gt), 1 / 1.3, rtol=1e-9)
    m = evaluate(pred, gt, K)
    assert m["reproj_px"] < 1e-6 and m["add_after_scale_mm"] < 1e-6


def test_ray_decomposition_pure_depth_error():
    gt = _skeleton()
    ray = gt / np.linalg.norm(gt, axis=-1, keepdims=True)
    along, lateral = ray_decomposition(gt + 0.05 * ray, gt)
    np.testing.assert_allclose(along, 0.05, atol=1e-12)
    np.testing.assert_allclose(lateral, 0.0, atol=1e-12)


def test_auc_and_add():
    gt = _skeleton()
    assert auc(add_per_sample(gt, gt)) == pytest.approx(1.0, abs=2e-3)
    assert add_per_sample(gt + np.array([0.01, 0, 0]), gt) == pytest.approx(0.01)
    assert bone_lengths(gt).shape == (4, 6)


@pytest.mark.parametrize("pooling", ["gap", "flatten", "attn"])
@pytest.mark.parametrize("kind", ["diffusion", "regression"])
def test_model_shapes(pooling, kind):
    cfg = load_config(overrides=[f"encoder.pooling={pooling}", f"head.kind={kind}", "encoder.pretrained=False",
                                 "encoder.backbone=resnet18", "head.timesteps=5", "data.image_height=64",
                                 "data.image_width=96"])
    model = PoseDiff(cfg, np.zeros(3), np.ones(3))
    image, kp = torch.randn(2, 3, 64, 96), torch.randn(2, 7, 3)
    loss = model.loss(image, kp)
    loss.backward()
    model.eval()
    assert model.predict(image, num_samples=3).shape == (2, 3, 7, 3)
