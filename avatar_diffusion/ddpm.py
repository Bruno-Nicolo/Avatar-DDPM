"""Pixel-space DDPM for RGB images at the configured resolution."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from avatar_diffusion.data import preprocessing_for


def timestep_embedding(timesteps: torch.Tensor, width: int) -> torch.Tensor:
    """Encode integer diffusion steps with sinusoidal frequencies."""

    half = width // 2
    frequencies = torch.exp(
        -math.log(10_000) * torch.arange(half, device=timesteps.device) / max(half - 1, 1)
    )
    angles = timesteps[:, None].float() * frequencies[None]
    embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
    return F.pad(embedding, (0, width - embedding.shape[1]))


class ResidualBlock(nn.Module):
    """Apply two convolutions and add a learned diffusion-time bias."""

    def __init__(self, in_channels: int, out_channels: int, time_channels: int):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, in_channels), nn.SiLU(), nn.Conv2d(in_channels, out_channels, 3, padding=1))
        self.time = nn.Linear(time_channels, out_channels)
        self.second = nn.Sequential(nn.GroupNorm(8, out_channels), nn.SiLU(), nn.Conv2d(out_channels, out_channels, 3, padding=1))
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, image: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        hidden = self.first(image) + self.time(F.silu(time))[:, :, None, None]
        return self.skip(image) + self.second(hidden)


class UNet(nn.Module):
    """Predict noise with full, half, and quarter-resolution residual features."""

    def __init__(self, base_channels: int = 32, image_size: int = 32):
        super().__init__()
        if base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a multiple of 8 and at least 8")
        c = base_channels
        preprocessing_for(image_size)
        self.image_size = image_size
        self.high_size, self.low_size = image_size, image_size // 2
        self.time = nn.Sequential(nn.Linear(c, c * 4), nn.SiLU(), nn.Linear(c * 4, c * 4))
        self.input = nn.Conv2d(5, c, 3, padding=1)
        coordinates = torch.linspace(-1, 1, image_size)
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y))[None], persistent=False)
        self.add_module(f"down{self.high_size}", ResidualBlock(c, c, c * 4))
        self.add_module(f"down{self.low_size}", ResidualBlock(c, c * 2, c * 4))
        self.middle = ResidualBlock(c * 2, c * 2, c * 4)
        self.add_module(f"up{self.low_size}", ResidualBlock(c * 4, c, c * 4))
        self.add_module(f"up{self.high_size}", ResidualBlock(c * 2, c, c * 4))
        self.output = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 3, 3, padding=1))
        self.downsample = nn.AvgPool2d(2)

    def forward(self, image: torch.Tensor, timesteps: torch.Tensor, context=None) -> torch.Tensor:
        if image.ndim != 4 or image.shape[1:] != (3, self.image_size, self.image_size):
            raise ValueError(f"Expected images with shape (batch, 3, {self.image_size}, {self.image_size})")
        time = self.time(timestep_embedding(timesteps, self.input.out_channels))
        positioned = torch.cat((image, self.coordinates.expand(image.shape[0], -1, -1, -1)), dim=1)
        high = self.apply_block(f"down{self.high_size}", self.input(positioned), time, context)
        low = self.apply_block(f"down{self.low_size}", self.downsample(high), time, context)
        middle = self.condition(self.apply_block("middle", self.downsample(low), time, context), context)
        low = self.apply_block(f"up{self.low_size}", torch.cat((F.interpolate(middle, scale_factor=2, mode="nearest"), low), dim=1), time, context)
        high = self.apply_block(f"up{self.high_size}", torch.cat((F.interpolate(low, scale_factor=2, mode="nearest"), high), dim=1), time, context)
        return self.output(high)

    def apply_block(self, name, features, time, context):
        """Apply a named U-Net block; conditional models may modulate its output."""
        return getattr(self, name)(features, time)

    def condition(self, features, context):
        """Leave the unconditional baseline features unchanged."""
        if context is not None:
            raise ValueError("Use a conditional denoiser for text context")
        return features


class DDPM(nn.Module):
    """Scaled linear variance schedule, noise-prediction loss, and ancestral sampling."""

    def __init__(self, denoiser: UNet, timesteps: int = 100):
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be at least 2")
        self.denoiser = denoiser
        scale = 1000 / timesteps
        betas = torch.linspace(1e-4 * scale, 0.02 * scale, timesteps)
        if betas[-1] >= 1:
            raise ValueError("timesteps must be at least 21 for the scaled linear schedule")
        alphas = 1 - betas
        cumulative = torch.cumprod(alphas, dim=0)
        previous = F.pad(cumulative[:-1], (1, 0), value=1.0)
        for name, value in {
            "betas": betas,
            "alphas": alphas,
            "cumulative_alphas": cumulative,
            "posterior_variance": betas * (1 - previous) / (1 - cumulative),
            "posterior_clean_coefficient": betas * previous.sqrt() / (1 - cumulative),
            "posterior_noisy_coefficient": (1 - previous) * alphas.sqrt() / (1 - cumulative),
        }.items():
            self.register_buffer(name, value, persistent=name not in ("posterior_clean_coefficient", "posterior_noisy_coefficient"))

    def noisy_image(self, clean: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Draw x_t from q(x_t | x_0) with supplied noise for repeatable probes."""

        cumulative = self.cumulative_alphas[timesteps, None, None, None]
        return cumulative.sqrt() * clean + (1 - cumulative).sqrt() * noise

    def loss(self, clean: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor, context=None) -> torch.Tensor:
        """Mean squared error between injected and predicted Gaussian noise."""

        return F.mse_loss(self.predict(self.noisy_image(clean, timesteps, noise), timesteps, context), noise)

    def predict(self, image, timesteps, context=None):
        """Predict noise with optional encoded text and its validity mask."""
        if context is None:
            return self.denoiser(image, timesteps)
        return self.denoiser(image, timesteps, context)

    @torch.no_grad()
    def sample(self, count: int, device: torch.device, generator: torch.Generator | None = None, context=None) -> torch.Tensor:
        """Run the learned reverse chain from Gaussian noise to clipped RGB pixels."""

        noise_device = generator.device if generator is not None else device
        size = self.denoiser.image_size
        image = torch.randn((count, 3, size, size), device=noise_device, generator=generator).to(device)
        for step in reversed(range(len(self.betas))):
            timesteps = torch.full((count,), step, device=device, dtype=torch.long)
            cumulative = self.cumulative_alphas[step]
            predicted_clean = (
                image - (1 - cumulative).sqrt() * self.predict(image, timesteps, context)
            ) / cumulative.sqrt()
            predicted_clean = predicted_clean.clamp(-1, 1)
            mean = (
                self.posterior_clean_coefficient[step] * predicted_clean
                + self.posterior_noisy_coefficient[step] * image
            )
            if step:
                image = mean + self.posterior_variance[step].sqrt() * torch.randn(
                    image.shape, device=noise_device, generator=generator
                ).to(device)
            else:
                image = mean
        return image.clamp(-1, 1)
