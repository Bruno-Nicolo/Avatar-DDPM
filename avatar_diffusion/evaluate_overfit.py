"""Generate fixed-seed samples and measure nearest-target coverage of a tiny set."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from avatar_diffusion.data import load_normalized_image
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.reference_model import ReferenceUNet


def compare_targets(samples: torch.Tensor, targets: torch.Tensor) -> dict:
    """Report nearest neighbors and conservative matches inside disjoint target balls.

    Distances use RGB pixels in [0, 1] over the union of target foreground masks.
    A match must lie within half the distance to the closest other target.
    This is an aligned-pixel diagnostic, not a perceptual quality metric.
    """
    if len(targets) < 2:
        raise ValueError("Coverage evaluation requires at least two targets")
    samples, targets = (samples + 1) / 2, (targets + 1) / 2
    mask = (targets < 0.98).any(dim=1).any(dim=0)
    if not mask.any():
        raise ValueError("Targets have no foreground")
    target_vectors = targets[:, :, mask].flatten(1)
    sample_vectors = samples[:, :, mask].flatten(1)
    distances = (sample_vectors[:, None] - target_vectors[None]).square().mean(-1).sqrt()
    pairwise = (target_vectors[:, None] - target_vectors[None]).square().mean(-1).sqrt()
    pairwise.fill_diagonal_(float("inf"))
    radii = pairwise.min(dim=1).values / 2
    nearest_distance, nearest = distances.min(dim=1)
    accepted = nearest_distance < radii[nearest]
    full_distances = (samples[:, None] - targets[None]).square().mean((2, 3, 4)).sqrt()
    return {
        "foreground_pixels": int(mask.sum()),
        "target_match_radii": radii.tolist(),
        "nearest_counts": torch.bincount(nearest, minlength=len(targets)).tolist(),
        "matched_counts": torch.bincount(nearest[accepted], minlength=len(targets)).tolist(),
        "rejected_count": int((~accepted).sum()),
        "samples": [
            {"nearest_target": int(nearest[i]), "foreground_rmse": float(nearest_distance[i]),
             "matched": bool(accepted[i]), "all_target_foreground_rmse": distances[i].tolist(),
             "full_image_nearest_target": int(full_distances[i].argmin())}
            for i in range(len(samples))
        ],
    }


def save_contact_sheet(samples: torch.Tensor, targets: torch.Tensor, rows: list[dict], path: Path) -> None:
    """Show all samples in seed order with target indices and matching decisions."""
    columns, cell_width, cell_height = 8, 104, 124
    header_height = 148
    sheet = Image.new("RGB", (columns * cell_width, header_height + ((len(samples) + 7) // 8) * cell_height), "white")
    draw = ImageDraw.Draw(sheet)

    def paste(image: torch.Tensor, x: int, y: int) -> None:
        pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
        sheet.paste(Image.fromarray(pixels).resize((96, 96), Image.Resampling.NEAREST), (x, y))

    if len(targets) > columns:
        raise ValueError("Contact sheet supports at most eight overfit targets")
    for index, target in enumerate(targets):
        paste(target, index * cell_width, 0)
        draw.text((index * cell_width, 98), f"Target {index}", fill="black")
    draw.text((0, 124), "Seed / nearest target; * = within matching radius", fill="black")
    for index, (sample, row) in enumerate(zip(samples, rows)):
        x, y = index % columns * cell_width, header_height + index // columns * cell_height
        paste(sample, x, y)
        marker = "*" if row["matched"] else "?"
        draw.text((x, y + 98), f"s{row['seed']} T{row['nearest_target']} {marker}", fill="black")
        draw.text((x, y + 110), f"RMSE {row['foreground_rmse']:.3f}", fill="black")
    sheet.save(path)


def evaluate(args: argparse.Namespace) -> dict:
    if args.count < 1:
        raise ValueError("count must be positive")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if args.reference:
        if "architecture" in config:
            raise ValueError("Expected an original SiLU checkpoint")
        denoiser = ReferenceUNet(config["base_channels"])
    else:
        if config.get("architecture") != "gelu_course":
            raise ValueError("Expected a GELU checkpoint; use --reference for original SiLU weights")
        denoiser = UNet(config["base_channels"])
    model = DDPM(denoiser, config["timesteps"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    names = checkpoint["training_images"]
    targets = torch.from_numpy(np.stack([load_normalized_image(args.data_root / name) for name in names]))
    started = time.monotonic()
    samples = []
    for seed in range(args.seed, args.seed + args.count):
        generator = torch.Generator().manual_seed(seed)
        samples.append(model.sample(1, torch.device("cpu"), generator=generator)[0])
    samples = torch.stack(samples)
    result = compare_targets(samples, targets)
    for index, row in enumerate(result["samples"]):
        row["seed"] = args.seed + index
    result.update({"checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                   "training_images": names, "count": args.count, "seed_start": args.seed,
                   "torch_version": str(torch.__version__), "device": "cpu",
                   "sampling_seconds": time.monotonic() - started,
                   "coverage": sum(count > 0 for count in result["matched_counts"]) / len(targets)})
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(samples, args.output / "samples.pt")
    save_contact_sheet(samples, targets, result["samples"], args.output / "coverage.png")
    (args.output / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/overfit-coverage"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=64)
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
