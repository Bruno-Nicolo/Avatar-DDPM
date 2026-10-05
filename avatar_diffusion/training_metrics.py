"""Fixed validation corruptions, image grids, and runtime measurements."""

import math
import resource
import sys

import torch
from PIL import Image
from torch.utils.data import DataLoader

from avatar_diffusion.dataset import AvatarDataset


def prepare_batch(model, batch, device):
    """Move pixels and optional caption tensors, encoding text once per batch."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device), None
    clean, ids, valid = (value.to(device) for value in batch)
    return clean, model.denoiser.encode_text(ids, valid)


@torch.no_grad()
def validation_loss(model, dataset: AvatarDataset, batch_size: int, seed: int, device: torch.device) -> float:
    """Average noise MSE over all validation pixels, with one fixed corruption per ID.

    Each sorted image index has its own CPU generator, independent of batch size,
    training RNGs, and previous validation calls. The last batch is weighted by size.
    """
    was_training = model.training
    model.eval()
    total_error, total_pixels, offset = 0.0, 0, 0
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0,
                        generator=torch.Generator().manual_seed(seed))
    try:
        for batch in loader:
            clean, context = prepare_batch(model, batch, device)
            steps, noises = [], []
            for index in range(offset, offset + len(clean)):
                generator = torch.Generator().manual_seed(seed + index)
                steps.append(torch.randint(len(model.betas), (1,), generator=generator))
                noises.append(torch.randn(clean.shape[1:], generator=generator))
            timesteps = torch.cat(steps).to(device)
            noise = torch.stack(noises).to(device)
            prediction = model.predict(model.noisy_image(clean, timesteps, noise), timesteps, context)
            total_error += (prediction - noise).square().cpu().double().sum().item()
            total_pixels += clean.numel()
            offset += len(clean)
    finally:
        model.train(was_training)
    result = total_error / total_pixels
    if not math.isfinite(result):
        raise FloatingPointError("Non-finite validation loss")
    return result


@torch.no_grad()
def sample_grid(model, seeds: list[int], device: torch.device, path, encoded_captions=None) -> float:
    """Generate the same independently seeded samples at every evaluation."""
    import time
    was_training = model.training
    model.eval()
    start = time.perf_counter()
    columns = min(8, len(seeds))
    grid = Image.new("RGB", (columns * 96, math.ceil(len(seeds) / columns) * 96), "white")
    try:
        for index, seed in enumerate(seeds):
            context = None
            if encoded_captions is not None:
                ids, valid = encoded_captions[index % len(encoded_captions)]
                context = model.denoiser.encode_text(ids[None].to(device), valid[None].to(device))
            image = model.sample(1, device, generator=torch.Generator().manual_seed(seed), context=context)[0]
            pixels = ((image.cpu().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
            grid.paste(Image.fromarray(pixels).resize((96, 96), Image.Resampling.NEAREST),
                       ((index % columns) * 96, (index // columns) * 96))
        grid.save(path)
    finally:
        model.train(was_training)
    return time.perf_counter() - start


def memory_usage(device: torch.device) -> dict:
    """Report process peak RSS and backend memory with explicit measurement semantics."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = {"process_peak_rss_mib": rss / (1024 ** 2 if sys.platform == "darwin" else 1024)}
    if device.type == "cuda":
        result["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
    elif device.type == "mps":
        result["mps_current_allocated_mib"] = torch.mps.current_allocated_memory() / 1024 ** 2
    return result
