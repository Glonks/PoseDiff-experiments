"""DDPM with an epsilon-prediction network (Ho et al., 2020), cosine schedule (Nichol & Dhariwal, 2021)."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    x = torch.arange(timesteps + 1, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(0, 0.999)


def _bcast(values: torch.Tensor, t: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return values[t].reshape(-1, *([1] * (like.ndim - 1))).to(like.dtype)


EpsModel = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]  # (x_t, t) -> eps


class DDPM(nn.Module):
    def __init__(self, timesteps: int, clip_x0: float | None = None):
        super().__init__()
        self.timesteps = timesteps
        self.clip_x0 = clip_x0
        betas = cosine_beta_schedule(timesteps)
        alphas = 1 - betas
        ac = torch.cumprod(alphas, 0)
        ac_prev = torch.cat([torch.ones(1, dtype=ac.dtype), ac[:-1]])
        post_var = betas * (1 - ac_prev) / (1 - ac)
        buffers = {
            "sqrt_ac": ac.sqrt(),
            "sqrt_one_minus_ac": (1 - ac).sqrt(),
            "post_coef_x0": betas * ac_prev.sqrt() / (1 - ac),
            "post_coef_xt": (1 - ac_prev) * alphas.sqrt() / (1 - ac),
            # posterior variance is 0 at t=0; use the t=1 value in the log (as guided-diffusion does)
            "post_log_var": torch.log(torch.cat([post_var[1:2], post_var[1:]])),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value.float(), persistent=False)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return _bcast(self.sqrt_ac, t, x0) * x0 + _bcast(self.sqrt_one_minus_ac, t, x0) * noise

    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        x0 = (x_t - _bcast(self.sqrt_one_minus_ac, t, x_t) * eps) / _bcast(self.sqrt_ac, t, x_t)
        if self.clip_x0 is not None:
            x0 = x0.clamp(-self.clip_x0, self.clip_x0)
        return x0

    @torch.no_grad()
    def sample(self, eps_model: EpsModel, shape: tuple[int, ...], device, generator=None) -> torch.Tensor:
        x = torch.randn(shape, device=device, generator=generator)
        for step in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            x0 = self.predict_x0(x, t, eps_model(x, t))
            mean = _bcast(self.post_coef_x0, t, x) * x0 + _bcast(self.post_coef_xt, t, x) * x
            if step > 0:
                noise = torch.randn(shape, device=device, generator=generator)
                x = mean + (0.5 * _bcast(self.post_log_var, t, x)).exp() * noise
            else:
                x = mean
        return x
