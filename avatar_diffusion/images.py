"""Convert normalized model outputs to displayable RGB pixels."""

import torch
from PIL import Image


def quantize(images: torch.Tensor) -> torch.Tensor:
    """Convert CHW images or batches from [-1, 1] to rounded uint8 pixels."""
    return ((images.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def to_pil(image: torch.Tensor) -> Image.Image:
    """Convert one normalized CHW tensor to a CPU RGB image for saving or grids."""
    pixels = quantize(image.detach()).cpu().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)
