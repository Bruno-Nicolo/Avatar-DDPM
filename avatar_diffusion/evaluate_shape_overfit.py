"""Measure fixed-seed face-shape response after a two-shape overfit run."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.attribute_probe import AttributeProbe
from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.sample_conditional import load_model, sample_prompt


def _rgb(image: torch.Tensor) -> Image.Image:
    pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)


@torch.no_grad()
def evaluate(checkpoint: Path, probe_path: Path, data_root: Path, output: Path, count: int = 16):
    if count < 2:
        raise ValueError("At least two seeds are needed to compare prompt and seed changes")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model, vocabulary, saved = load_model(checkpoint)
    if saved["config"]["text"].get("caption_style") != "face-pair":
        raise ValueError("This diagnostic requires face-pair captions")
    names = saved["training_images"]
    attrs = [read_attributes((data_root / name).with_suffix(".csv")) for name in names]
    colors = {row["face_color"] for row in attrs}
    shapes = sorted({row["face_shape"] for row in attrs})
    if len(names) < 2 or len(colors) != 1 or len(shapes) != 2:
        raise ValueError("Checkpoint must contain one color and exactly two face shapes")
    prompts = [caption_from_attributes(next(row for row in attrs if row["face_shape"] == shape),
                                       ("face_color", "face_shape")) for shape in shapes]
    real = torch.stack([torch.from_numpy(load_normalized_image(data_root / name, saved["config"]["image_size"])) for name in names])
    validation_names = saved["validation_images"]
    validation_attrs = [read_attributes((data_root / name).with_suffix(".csv"))
                        for name in validation_names]
    validation = torch.stack([torch.from_numpy(load_normalized_image(data_root / name, saved["config"]["image_size"]))
                              for name in validation_names])
    probe_saved = torch.load(probe_path, map_location="cpu", weights_only=True)
    probe = AttributeProbe(saved["config"]["image_size"]).eval()
    probe.load_state_dict(probe_saved["model"])
    started = time.perf_counter()
    samples = torch.stack([sample_prompt(model, vocabulary, prompt, seed)
                           for prompt in prompts for seed in range(count)])
    sampling_seconds = time.perf_counter() - started
    real_color_logits, real_shape_logits = probe(real)
    validation_color_logits, validation_shape_logits = probe(validation)
    sample_color_logits, sample_shape_logits = probe(samples)
    predictions = sample_shape_logits.argmax(1).reshape(2, count)
    color_predictions = sample_color_logits.argmax(1)
    shape_change = predictions[0] != predictions[1]
    target_matches = torch.stack((predictions[0] == shapes[0], predictions[1] == shapes[1]))
    paired_rmse = ((samples[:count] - samples[count:]).square().mean((1, 2, 3)) / 4).sqrt()
    by_shape = samples.reshape(2, count, *samples.shape[1:])
    seed_rmse = ((by_shape[:, 0] - by_shape[:, 1]).square().mean((1, 2, 3)) / 4).sqrt()
    encoded = [vocabulary.encode(prompt) for prompt in prompts]
    ids = torch.stack([torch.from_numpy(encoded[shapes.index(row["face_shape"])][0]) for row in attrs])
    valid = torch.stack([torch.from_numpy(encoded[shapes.index(row["face_shape"])][1]) for row in attrs])
    correct_context = model.denoiser.encode_text(ids, valid)
    swapped_ids = torch.stack([torch.from_numpy(encoded[1 - shapes.index(row["face_shape"])][0]) for row in attrs])
    swapped_valid = torch.stack([torch.from_numpy(encoded[1 - shapes.index(row["face_shape"])][1]) for row in attrs])
    wrong_context = model.denoiser.encode_text(swapped_ids, swapped_valid)
    generator = torch.Generator().manual_seed(10_042)
    noise = torch.randn(real.shape, generator=generator)
    correct, wrong = [], []
    for timestep in (10, 30, 50, 70, 90):
        times = torch.full((len(names),), min(timestep, len(model.betas) - 1), dtype=torch.long)
        correct.append(model.loss(real, times, noise, correct_context).item())
        wrong.append(model.loss(real, times, noise, wrong_context).item())
    result = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
        "step": saved["step"], "training_images": names,
        "validation_images": validation_names,
        "color": next(iter(colors)), "shapes": shapes, "prompts": prompts,
        "seeds": list(range(count)),
        "real_color_predictions": real_color_logits.argmax(1).tolist(),
        "real_shape_predictions": real_shape_logits.argmax(1).tolist(),
        "validation_color_predictions": validation_color_logits.argmax(1).tolist(),
        "validation_shape_predictions": validation_shape_logits.argmax(1).tolist(),
        "validation_shape_accuracy": (validation_shape_logits.argmax(1) == torch.tensor(
            [row["face_shape"] for row in validation_attrs])).float().mean().item(),
        "generated_shape_predictions": predictions.tolist(),
        "generated_color_predictions": color_predictions.reshape(2, count).tolist(),
        "shape_target_accuracy": target_matches.float().mean().item(),
        "paired_shape_prediction_change_rate": shape_change.float().mean().item(),
        "original_color_retention": (color_predictions == next(iter(colors))).float().mean().item(),
        "mean_shape_edit_rmse": paired_rmse.mean().item(),
        "mean_seed_change_rmse": seed_rmse.mean().item(),
        "correct_caption_noise_mse": sum(correct) / len(correct),
        "swapped_shape_caption_noise_mse": sum(wrong) / len(wrong),
        "swapped_to_correct_mse_ratio": sum(wrong) / sum(correct),
        "sampling_seconds": sampling_seconds,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.save(samples, output / "samples.pt")
    shown = min(count, 8)
    sheet = Image.new("RGB", ((shown + 1) * 100, 2 * 120), "white")
    draw = ImageDraw.Draw(sheet)
    for row, shape in enumerate(shapes):
        target_index = next(index for index, item in enumerate(attrs) if item["face_shape"] == shape)
        images = [real[target_index], *by_shape[row, :shown]]
        for column, image in enumerate(images):
            sheet.paste(_rgb(image).resize((96, 96), Image.Resampling.NEAREST),
                        (column * 100, row * 120))
            label = f"shape {shape}" if column == 0 else f"seed {column - 1}"
            draw.text((column * 100, row * 120 + 98), label, fill="black")
    sheet.save(output / "examples.png")
    print(json.dumps({key: value for key, value in result.items() if key not in
                      ("training_images", "prompts", "seeds", "generated_shape_predictions",
                       "generated_color_predictions")}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe", type=Path,
                        default=Path("checkpoints/conditional-full-32x32-step5000/attribute-probe.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/shape-overfit-evaluation"))
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.probe, args.data_root, args.output, args.count)


if __name__ == "__main__":
    main()
