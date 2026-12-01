import torch
import torch.nn as nn

from typing import Callable, Optional


# noisy_input, timesteps -> predicted_noise
NoisePredictor = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def cosine_beta_schedule(num_timesteps: int, offset: float = 0.008) -> torch.Tensor:
    """Cosine schedule from Improved DDPM (Nichol and Dhariwal, 2021)"""
    steps = torch.arange(num_timesteps + 1, dtype=torch.float64)

    alphas_cumprod = torch.cos(((steps / num_timesteps) + offset) / (1 + offset) * torch.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]

    return betas.clamp(0, 0.999)


class DDPM(nn.Module):
    """Denoising diffusion with an epsilon-predicting network (Ho et al., 2020)"""

    def __init__(self, num_timesteps: int, clip_x0: Optional[float] = None):
        super().__init__()

        self.num_timesteps = num_timesteps
        self.clip_x0 = clip_x0

        betas = cosine_beta_schedule(num_timesteps)
        alphas = 1 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_previous = torch.cat([torch.ones(1, dtype=alphas_cumprod.dtype), alphas_cumprod[:-1]])

        posterior_variance = betas * (1 - alphas_cumprod_previous) / (1 - alphas_cumprod)

        buffers = {
            'sqrt_alphas_cumprod':           alphas_cumprod.sqrt(),
            'sqrt_one_minus_alphas_cumprod': (1 - alphas_cumprod).sqrt(),
            'posterior_x0_coefficient':      betas * alphas_cumprod_previous.sqrt() / (1 - alphas_cumprod),
            'posterior_xt_coefficient':      (1 - alphas_cumprod_previous) * alphas.sqrt() / (1 - alphas_cumprod),
            # the variance is 0 at t = 0, so the log uses the t = 1 value there (as guided-diffusion does)
            'posterior_log_variance':        torch.log(torch.cat([posterior_variance[1:2], posterior_variance[1:]])),
        }
        for name, value in buffers.items():
            self.register_buffer(name, value.float(), persistent=False)

    @staticmethod
    def _gather(values: torch.Tensor, timesteps: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return (
            values[timesteps]
            .reshape(-1, *([1] * (like.ndim - 1)))
            .to(like.dtype)
        )

    def add_noise(self, x0: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            self._gather(self.sqrt_alphas_cumprod, timesteps, x0) * x0 +
            self._gather(self.sqrt_one_minus_alphas_cumprod, timesteps, x0) * noise
        )

    def predict_x0(self, noisy_input: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        x0 = (
            (noisy_input - self._gather(self.sqrt_one_minus_alphas_cumprod, timesteps, noisy_input) * noise) /
            self._gather(self.sqrt_alphas_cumprod, timesteps, noisy_input)
        )

        if self.clip_x0 is not None:
            x0 = x0.clamp(-self.clip_x0, self.clip_x0)

        return x0

    # no torch.no_grad here: inference wraps it, saliency maps backpropagate through the sampler
    def sample(
        self,
        noise_predictor: NoisePredictor,
        shape: tuple[int, ...],
        device: torch.device | str,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        x = torch.randn(shape, device=device, generator=generator)

        for step in reversed(range(self.num_timesteps)):
            timesteps = torch.full((shape[0],), step, device=device, dtype=torch.long)

            x0 = self.predict_x0(x, timesteps, noise_predictor(x, timesteps))

            posterior_mean = (
                self._gather(self.posterior_x0_coefficient, timesteps, x) * x0 +
                self._gather(self.posterior_xt_coefficient, timesteps, x) * x
            )

            if step == 0:
                x = posterior_mean
                continue

            noise = torch.randn(shape, device=device, generator=generator)
            x = posterior_mean + (0.5 * self._gather(self.posterior_log_variance, timesteps, x)).exp() * noise

        return x
