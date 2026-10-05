"""Render all fixed pilot samples beside the corresponding 2,000-update sample."""

import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.data import load_normalized_image


def main():
    artifact = Path(__file__).resolve().parent
    initial_dir = artifact.parent / "conditional-64x64-128-pilot-step2000"
    metrics = [json.loads((path / "pilot-metrics.json").read_text()) for path in (initial_dir, artifact)]
    rows = metrics[1]["rows"]
    if len(rows) != 16 or len(metrics[0]["rows"]) != 16:
        raise ValueError("Compare all 16 declared prompts")
    for before, after in zip(metrics[0]["rows"], rows):
        if any(before[key] != after[key] for key in ("split", "image", "prompt", "seeds")):
            raise ValueError("Compare identical IDs, captions and seeds")
    samples = [torch.load(path / "pilot-samples.pt", map_location="cpu", weights_only=True)
               for path in (initial_dir, artifact)]
    if any(tensor.shape != (32, 3, 64, 64) or not torch.isfinite(tensor).all() for tensor in samples):
        raise ValueError("Expected every declared finite sample")
    for split_index, split in enumerate(("train", "validation")):
        for start in (0, 4):
            sheet = Image.new("RGB", (5 * 96, 4 * 120), "white")
            draw = ImageDraw.Draw(sheet)
            for row, index in enumerate(range(start, start + 4)):
                prompt_index = split_index * 8 + index
                record = rows[prompt_index]
                if record["split"] != split or record["seeds"] != [0, 1]:
                    raise ValueError("Keep the declared split order and seeds")
                target = torch.from_numpy(load_normalized_image(Path("data/raw/cartoonset10k") / record["image"], 64))
                cells = [(target, f"{split} {index}")]
                for seed in (0, 1):
                    cells.extend((tensor[prompt_index * 2 + seed], f"{step // 1000}k seed {seed}")
                                 for tensor, step in zip(samples, (2000, 4000)))
                for column, (image, label) in enumerate(cells):
                    pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
                    sheet.paste(Image.fromarray(pixels).resize((96, 96), Image.Resampling.NEAREST),
                                (column * 96, row * 120))
                    draw.text((column * 96, row * 120 + 98), label, fill="black")
            sheet.save(artifact / f"comparison-{split}-{start:02d}-{start + 3:02d}.png")


if __name__ == "__main__":
    main()
