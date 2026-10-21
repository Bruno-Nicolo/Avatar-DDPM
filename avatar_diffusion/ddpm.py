"""Pixel-space DDPM for 32×32 RGB images."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional


def timestep_embedding(timesteps: torch.Tensor, width: int) -> torch.Tensor:
    """Encode diffusion steps with slow and fast sinusoids so the network can distinguish noise levels."""

    # GroupNorm requires width divisible by eight, so the two halves need no padding.
    half = width // 2
    frequencies = torch.exp(
        -math.log(10_000) * torch.arange(half, device=timesteps.device) / (half - 1)
    )
    angles = timesteps[:, None].float() * frequencies[None]
    return torch.cat((angles.sin(), angles.cos()), dim=1)


class ResidualBlock(nn.Module):
    """Apply two convolutions with a diffusion-time bias shared by all spatial positions."""

    def __init__(self, in_channels: int, out_channels: int, time_channels: int, activation=nn.GELU):
        super().__init__()
        self.first = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            activation(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.time = nn.Linear(time_channels, out_channels)
        self.time_activation = activation()
        self.second = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            activation(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, image: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        time_bias = self.time(self.time_activation(time))[:, :, None, None]
        hidden = self.first(image) + time_bias
        return self.skip(image) + self.second(hidden)


class UNet(nn.Module):
    """Predict noise with an encoder, an 8×8 bottleneck and a decoder.

    Each decoder block receives the encoder features at the same resolution.
    These skip connections retain details lost through downsampling; the two
    coordinate channels tell convolutions where each pixel lies in the image.
    GELU is used for training; frozen SiLU experiments supply their activation.
    The output has no activation because Gaussian noise is unbounded.
    """

    def __init__(self, base_channels: int = 32, activation=nn.GELU):
        super().__init__()
        c = base_channels
        self.time = nn.Sequential(
            nn.Linear(c, c * 4),
            activation(),
            nn.Linear(c * 4, c * 4),
        )
        self.input = nn.Conv2d(5, c, 3, padding=1)
        coordinates = torch.linspace(-1, 1, 32)
        y, x = torch.meshgrid(coordinates, coordinates, indexing="ij")
        self.register_buffer("coordinates", torch.stack((x, y))[None], persistent=False)
        self.down32 = ResidualBlock(c, c, c * 4, activation)
        self.down16 = ResidualBlock(c, c * 2, c * 4, activation)
        self.middle = ResidualBlock(c * 2, c * 2, c * 4, activation)
        self.up16 = ResidualBlock(c * 4, c, c * 4, activation)
        self.up32 = ResidualBlock(c * 2, c, c * 4, activation)
        self.output = nn.Sequential(
            nn.GroupNorm(8, c),
            activation(),
            nn.Conv2d(c, 3, 3, padding=1),
        )
        self.downsample = nn.AvgPool2d(2)

    def forward(self, image: torch.Tensor, timesteps: torch.Tensor, context=None) -> torch.Tensor:
        """Map (B, 3, 32, 32) noisy pixels and diffusion steps to predicted noise."""
        time = self.time(timestep_embedding(timesteps, self.input.out_channels))
        coordinates = self.coordinates.expand(image.shape[0], -1, -1, -1)
        positioned = torch.cat((image, coordinates), dim=1)

        encoded32 = self.down32(self.input(positioned), time)
        encoded16 = self.down16(self.downsample(encoded32), time)
        bottleneck = self.middle(self.downsample(encoded16), time)
        bottleneck = self.condition(bottleneck, context)

        upsampled16 = functional.interpolate(bottleneck, scale_factor=2, mode="nearest")
        decoded16 = self.up16(torch.cat((upsampled16, encoded16), dim=1), time)
        upsampled32 = functional.interpolate(decoded16, scale_factor=2, mode="nearest")
        decoded32 = self.up32(torch.cat((upsampled32, encoded32), dim=1), time)
        return self.output(decoded32)

    def condition(self, features, context):
        """Leave the unconditional baseline features unchanged."""
        return features


class DDPM(nn.Module):
    """Scaled linear variance schedule, noise-prediction loss, and ancestral sampling.

    beta_t is the noise variance added at step t; alpha_bar_t is the cumulative
    product of (1 - beta_t), the fraction of the original signal variance retained.
    """

    def __init__(self, denoiser: UNet, timesteps: int = 100):
        super().__init__()
        self.denoiser = denoiser
        scale = 1000 / timesteps
        betas = torch.linspace(1e-4 * scale, 0.02 * scale, timesteps)
        alphas = 1 - betas
        cumulative = torch.cumprod(alphas, dim=0)
        previous = functional.pad(cumulative[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("cumulative_alphas", cumulative)
        self.register_buffer("posterior_variance", betas * (1 - previous) / (1 - cumulative))
        self.register_buffer(
            "posterior_clean_coefficient", betas * previous.sqrt() / (1 - cumulative),
            persistent=False,
        )
        self.register_buffer(
            "posterior_noisy_coefficient", (1 - previous) * alphas.sqrt() / (1 - cumulative),
            persistent=False,
        )

    def noisy_image(self, clean: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Mix clean pixels and noise directly at step t, without simulating earlier steps."""

        cumulative = self.cumulative_alphas[timesteps, None, None, None]
        return cumulative.sqrt() * clean + (1 - cumulative).sqrt() * noise

    def loss(self, clean: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor, context=None) -> torch.Tensor:
        """Mean squared error between injected and predicted Gaussian noise."""

        noisy = self.noisy_image(clean, timesteps, noise)
        predicted_noise = self.predict(noisy, timesteps, context)
        return functional.mse_loss(predicted_noise, noise)

    def predict(self, image, timesteps, context=None):
        """Predict noise with optional encoded text and its validity mask."""
        if context is None:
            return self.denoiser(image, timesteps)
        return self.denoiser(image, timesteps, context)

    @torch.no_grad()
    def sample(self, generator: torch.Generator | None = None, context=None) -> torch.Tensor:
        """Generate one image as a (1, 3, 32, 32) tensor in [-1, 1]."""

        device = self.betas.device
        noise_device = generator.device if generator is not None else device
        image = torch.randn((1, 3, 32, 32), device=noise_device, generator=generator).to(device)
        for step in reversed(range(len(self.betas))):
            timesteps = torch.full((1,), step, device=device, dtype=torch.long)
            cumulative = self.cumulative_alphas[step]
            # Invert the forward noise mixture to estimate clean pixels, then compute x_{t-1}.
            predicted_clean = (
                image - (1 - cumulative).sqrt() * self.predict(image, timesteps, context)
            ) / cumulative.sqrt()
            predicted_clean = predicted_clean.clamp(-1, 1)
            mean = (
                self.posterior_clean_coefficient[step] * predicted_clean
                + self.posterior_noisy_coefficient[step] * image
            )
            image = mean
            # The final transition returns the clean estimate without adding fresh noise.
            if step > 0:
                noise = torch.randn(
                    image.shape, device=noise_device, generator=generator
                ).to(device)
                image = image + self.posterior_variance[step].sqrt() * noise
        return image.clamp(-1, 1)
