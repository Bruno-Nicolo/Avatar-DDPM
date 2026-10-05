"""Render every fixed seed beside its 8,000-update state without sample selection."""

import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.data import load_normalized_image


def main():
    artifact = Path(__file__).resolve().parent
    control = artifact.parent / "conditional-64x64-width64-step8000"
    metrics = json.loads((artifact / "overfit-metrics.json").read_text())
    reference = json.loads((control / "overfit-metrics.json").read_text())
    if metrics["training_images"] != reference["training_images"] or metrics["seeds"] != list(range(16)):
        raise ValueError("Compare identical source IDs and all fixed seeds")
    samples = [torch.load(path / "overfit-samples.pt", weights_only=True, map_location="cpu")
               for path in (control, artifact)]
    if any(tensor.shape != (64, 3, 64, 64) for tensor in samples):
        raise ValueError("Expected 64 RGB samples at 64×64 per model")
    targets = [torch.from_numpy(load_normalized_image(Path("data/raw/cartoonset10k") / name, 64))
               for name in metrics["training_images"]]
    for start in range(0, 16, 4):
        sheet = Image.new("RGB", (9 * 96, 4 * 120), "white")
        draw = ImageDraw.Draw(sheet)
        for row, target in enumerate(targets):
            cells = [(target, f"target {row}")]
            for seed in range(start, start + 4):
                cells.extend((tensor[row * 16 + seed], f"{step // 1000}k seed {seed}")
                             for tensor, step in zip(samples, (8000, 12000)))
            for column, (image, label) in enumerate(cells):
                pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
                sheet.paste(Image.fromarray(pixels).resize((96, 96), Image.Resampling.NEAREST),
                            (column * 96, row * 120))
                draw.text((column * 96, row * 120 + 98), label, fill="black")
        sheet.save(artifact / f"comparison-seeds-{start:02d}-{start + 3:02d}.png")


if __name__ == "__main__":
    main()
