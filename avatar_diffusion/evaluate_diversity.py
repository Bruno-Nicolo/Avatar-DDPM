"""Measure same-prompt diversity across fixed generation seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.captions import CAPTION_STYLES, caption_from_attributes
from avatar_diffusion.data import read_attributes
from avatar_diffusion.sample_conditional import load_model, sample_prompt


def evaluate(checkpoint: Path, selection_path: Path, data_root: Path, output: Path,
             prompts: int = 16, seeds: int = 8) -> dict:
    """Sample the same fresh quality-evaluation prompts with seeds 0 through N−1."""
    if prompts < 1 or seeds < 2:
        raise ValueError("Expected at least one prompt and two seeds")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    selection = json.loads(selection_path.read_text())
    if selection["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
        raise ValueError("Diversity selection and checkpoint differ")
    rows = selection["records"][:prompts]
    if len(rows) != prompts:
        raise ValueError("Selection contains too few prompts")
    model, vocabulary, saved = load_model(checkpoint)
    fields = CAPTION_STYLES[saved["config"]["text"].get("caption_style", "full")]
    output.mkdir(parents=True, exist_ok=True)
    sheet = Image.new("RGB", (seeds * 72, prompts * 88), "white")
    draw = ImageDraw.Draw(sheet)
    results = []
    started = time.perf_counter()
    for index, row in enumerate(rows):
        attrs = read_attributes((data_root / row["image"]).with_suffix(".csv"))
        prompt = caption_from_attributes(attrs, fields)
        samples = torch.stack([sample_prompt(model, vocabulary, prompt, seed)
                               for seed in range(seeds)])
        distances = torch.pdist(((samples + 1) / 2).flatten(1)) / samples[0].numel() ** 0.5
        results.append({"image": row["image"], "prompt": prompt,
                        "mean_pairwise_pixel_rmse": distances.mean().item(),
                        "min_pairwise_pixel_rmse": distances.min().item()})
        for seed, sample in enumerate(samples):
            pixels = ((sample + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
            image = Image.fromarray(pixels).resize((64, 64), Image.Resampling.NEAREST)
            sheet.paste(image, (seed * 72, index * 88))
            draw.text((seed * 72, index * 88 + 65), f"s{seed}", fill="black")
    seconds = time.perf_counter() - started
    sheet.save(output / "examples.png")
    result = {"checkpoint_sha256": selection["checkpoint_sha256"],
              "quality_selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
              "split": selection["split"], "prompts": prompts, "seeds": list(range(seeds)),
              "mean_pairwise_pixel_rmse": sum(row["mean_pairwise_pixel_rmse"] for row in results) / prompts,
              "min_pairwise_pixel_rmse": min(row["min_pairwise_pixel_rmse"] for row in results),
              "sampling_seconds": seconds, "rows": results}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/conditional-full-32x32-step5000/checkpoint.pt"))
    parser.add_argument("--selection", type=Path,
                        default=Path("data/runs/conditional-quality-test/selection.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/conditional-diversity"))
    parser.add_argument("--prompts", type=int, default=16)
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.selection, args.data_root, args.output, args.prompts, args.seeds)


if __name__ == "__main__":
    main()
