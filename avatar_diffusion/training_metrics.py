"""Validation loss, sample images, and memory use."""

import math
import resource
import sys
import time

import torch
from PIL import Image
from torch.utils.data import DataLoader

from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.images import to_pil


def prepare_batch(model, batch, device):
    """Move a batch to the device and encode its captions, if present."""
    # Batches without text contain only images.
    if isinstance(batch, torch.Tensor):
        return batch.to(device), None

    clean, ids, valid = (value.to(device) for value in batch)
    return clean, model.denoiser.encode_text(ids, valid)


@torch.no_grad()
def validation_loss(model, dataset: AvatarDataset, batch_size: int, seed: int, device: torch.device) -> float:
    """Measure noise prediction error on the validation images."""
    # Use the same random numbers at every validation.
    generator = torch.Generator().manual_seed(seed)
    # Choose a noise level and random noise for each image.
    timesteps = torch.randint(len(model.betas), (len(dataset),), generator=generator)
    noise = torch.randn(dataset.images.shape, generator=generator)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, generator=generator)

    # Switch to evaluation mode. No gradients are needed here.
    was_training = model.training
    model.eval()
    total_error, offset = 0.0, 0
    try:
        for batch in loader:
            clean, context = prepare_batch(model, batch, device)
            # Use the noise and timesteps assigned to this batch.
            end = offset + len(clean)
            loss = model.loss(clean, timesteps[offset:end].to(device), noise[offset:end].to(device), context)
            # Count smaller batches according to their number of images.
            total_error += loss.item() * len(clean)
            offset = end
    finally:
        # Return to the previous mode, even if validation fails.
        model.train(was_training)

    result = total_error / len(dataset)
    if not math.isfinite(result):
        raise FloatingPointError("Non-finite validation loss")
    return result


@torch.no_grad()
def sample_grid(model, seeds: list[int], device: torch.device, path, encoded_captions=None) -> float:
    """Generate sample images and save them in a grid."""
    was_training = model.training
    model.eval()
    start = time.perf_counter()
    cell_size = 96
    columns = min(8, len(seeds))
    rows = math.ceil(len(seeds) / columns)
    grid = Image.new("RGB", (columns * cell_size, rows * cell_size), "white")

    try:
        for index, seed in enumerate(seeds):
            context = None
            if encoded_captions is not None:
                # Reuse captions when there are more seeds than captions.
                ids, valid = encoded_captions[index % len(encoded_captions)]
                context = model.denoiser.encode_text(ids[None].to(device), valid[None].to(device))
            # Start from the same noise to compare training progress.
            image = model.sample(generator=torch.Generator().manual_seed(seed), context=context)[0]
            preview = to_pil(image).resize((cell_size, cell_size), Image.Resampling.NEAREST)
            column, row = index % columns, index // columns
            grid.paste(preview, (column * cell_size, row * cell_size))
        grid.save(path)
    finally:
        model.train(was_training)

    return time.perf_counter() - start


def memory_usage(device: torch.device) -> dict:
    """Report memory use in MiB for the process and the selected device."""
    # macOS reports RAM in bytes; Linux reports it in KiB.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"process_peak_rss_mib": rss / (1024 ** 2 if sys.platform == "darwin" else 1024)}

    if device.type == "cuda":
        result["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
    elif device.type == "mps":
        result["mps_current_allocated_mib"] = torch.mps.current_allocated_memory() / 1024 ** 2

    return result
