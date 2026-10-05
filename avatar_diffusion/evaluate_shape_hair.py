"""Check shape edits with hair and sampling seed fixed on a four-prompt overfit run."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.attribute_probe import AttributeProbe
from avatar_diffusion.captions import CAPTION_STYLES, caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.evaluate_overfit import compare_targets
from avatar_diffusion.sample_conditional import load_model, sample_prompt


def hair_phrase(attrs: dict[str, int]) -> str:
    """Group raw hair variants by the phrase used in training captions."""
    return ATTRIBUTE_LABELS["hair"][attrs["hair"]]


def _image(image: torch.Tensor) -> Image.Image:
    pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)


@torch.no_grad()
def evaluate(checkpoint: Path, probe_path: Path, data_root: Path, output: Path, count: int = 16):
    if count < 2:
        raise ValueError("At least two seeds are needed for paired comparisons")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model, vocabulary, saved = load_model(checkpoint)
    if saved["config"]["text"].get("caption_style") != "face-pair-hair":
        raise ValueError("This diagnostic requires face-pair-hair captions")
    records = {}
    for name in saved["training_images"]:
        attrs = read_attributes((data_root / name).with_suffix(".csv"))
        key = hair_phrase(attrs), attrs["face_shape"]
        if key in records:
            raise ValueError("Duplicate shape-hair training combination")
        records[key] = name, attrs
    hairs = sorted({hair for hair, _ in records})
    shapes = sorted({shape for _, shape in records})
    colors = {attrs["face_color"] for _, attrs in records.values()}
    if len(hairs) != 2 or len(shapes) != 2 or len(colors) != 1 or len(records) != 4:
        raise ValueError("Expected one color and a complete two-shape by two-hair grid")
    keys = [(hair, shape) for hair in hairs for shape in shapes]
    names = [records[key][0] for key in keys]
    prompts = [caption_from_attributes(records[key][1], CAPTION_STYLES["face-pair-hair"])
               for key in keys]
    targets = torch.stack([torch.from_numpy(load_normalized_image(data_root / name, saved["config"]["image_size"])) for name in names])
    probe_saved = torch.load(probe_path, map_location="cpu", weights_only=True)
    probe = AttributeProbe(saved["config"]["image_size"]).eval()
    probe.load_state_dict(probe_saved["model"])
    started = time.perf_counter()
    samples = torch.stack([sample_prompt(model, vocabulary, prompt, seed)
                           for prompt in prompts for seed in range(count)])
    sampling_seconds = time.perf_counter() - started
    target_color_logits, target_shape_logits = probe(targets)
    color_logits, shape_logits = probe(samples)
    shape_predictions = shape_logits.argmax(1).reshape(2, 2, count)
    color_predictions = color_logits.argmax(1).reshape(2, 2, count)
    target_shape = torch.tensor(shapes)[None, :, None]
    paired_shape_change = shape_predictions[:, 0] != shape_predictions[:, 1]
    images = samples.reshape(2, 2, count, *samples.shape[1:])
    shape_rmse = ((images[:, 0] - images[:, 1]).square().mean((2, 3, 4)) / 4).sqrt()
    hair_rmse = ((images[0] - images[1]).square().mean((2, 3, 4)) / 4).sqrt()
    seed_rmse = ((images[:, :, 0] - images[:, :, 1]).square().mean((2, 3, 4)) / 4).sqrt()
    nearest = compare_targets(samples, targets)
    encoded = [vocabulary.encode(prompt) for prompt in prompts]
    def context_for(indices):
        ids = torch.stack([torch.from_numpy(encoded[index][0]) for index in indices])
        valid = torch.stack([torch.from_numpy(encoded[index][1]) for index in indices])
        return model.denoiser.encode_text(ids, valid)
    correct_context = context_for(range(4))
    wrong_shape_context = context_for((1, 0, 3, 2))
    wrong_hair_context = context_for((2, 3, 0, 1))
    generator = torch.Generator().manual_seed(10_042)
    noise = torch.randn(targets.shape, generator=generator)
    losses = {"correct": [], "wrong_shape": [], "wrong_hair": []}
    for timestep in (10, 30, 50, 70, 90):
        times = torch.full((4,), min(timestep, len(model.betas) - 1), dtype=torch.long)
        for name, context in (("correct", correct_context),
                              ("wrong_shape", wrong_shape_context),
                              ("wrong_hair", wrong_hair_context)):
            losses[name].append(model.loss(targets, times, noise, context).item())
    real_validation = torch.stack([torch.from_numpy(load_normalized_image(data_root / name, saved["config"]["image_size"]))
                                   for name in saved["validation_images"]])
    validation_color, validation_shape = probe(real_validation)
    result = {
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
        "step": saved["step"], "training_images": names,
        "validation_images": saved["validation_images"],
        "color": next(iter(colors)), "shapes": shapes, "hair_phrases": hairs,
        "prompts": prompts, "seeds": list(range(count)),
        "real_target_color_predictions": target_color_logits.argmax(1).tolist(),
        "real_target_shape_predictions": target_shape_logits.argmax(1).tolist(),
        "real_validation_color_predictions": validation_color.argmax(1).tolist(),
        "real_validation_shape_predictions": validation_shape.argmax(1).tolist(),
        "generated_shape_predictions": shape_predictions.tolist(),
        "generated_color_predictions": color_predictions.tolist(),
        "shape_target_accuracy": (shape_predictions == target_shape).float().mean().item(),
        "paired_shape_prediction_change_rate": paired_shape_change.float().mean().item(),
        "color_retention": (color_predictions == next(iter(colors))).float().mean().item(),
        "requested_nearest_target_accuracy": sum(
            row["nearest_target"] == index // count for index, row in enumerate(nearest["samples"])) / len(samples),
        "requested_accepted_target_accuracy": sum(
            row["nearest_target"] == index // count and row["matched"]
            for index, row in enumerate(nearest["samples"])) / len(samples),
        "mean_shape_edit_rmse": shape_rmse.mean().item(),
        "mean_hair_edit_rmse": hair_rmse.mean().item(),
        "mean_seed_change_rmse": seed_rmse.mean().item(),
        "correct_caption_noise_mse": sum(losses["correct"]) / len(losses["correct"]),
        "wrong_shape_caption_noise_mse": sum(losses["wrong_shape"]) / len(losses["wrong_shape"]),
        "wrong_hair_caption_noise_mse": sum(losses["wrong_hair"]) / len(losses["wrong_hair"]),
        "wrong_shape_to_correct_mse_ratio": sum(losses["wrong_shape"]) / sum(losses["correct"]),
        "wrong_hair_to_correct_mse_ratio": sum(losses["wrong_hair"]) / sum(losses["correct"]),
        "sampling_seconds": sampling_seconds,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.save(samples, output / "samples.pt")
    shown = min(count, 8)
    sheet = Image.new("RGB", ((shown + 1) * 100, 4 * 120), "white")
    draw = ImageDraw.Draw(sheet)
    for index, key in enumerate(keys):
        sequence = [targets[index], *samples[index * count:index * count + shown]]
        for column, image in enumerate(sequence):
            sheet.paste(_image(image).resize((96, 96), Image.Resampling.NEAREST),
                        (column * 100, index * 120))
            label = f"h{index // 2} s{key[1]}" if column == 0 else f"seed {column - 1}"
            draw.text((column * 100, index * 120 + 98), label, fill="black")
    sheet.save(output / "examples.png")
    print(json.dumps({key: value for key, value in result.items() if key not in
                      ("training_images", "validation_images", "prompts", "seeds",
                       "generated_shape_predictions", "generated_color_predictions")}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--probe", type=Path,
                        default=Path("checkpoints/conditional-full-32x32-step5000/attribute-probe.pt"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/shape-hair-factorial-evaluation"))
    parser.add_argument("--count", type=int, default=16)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.probe, args.data_root, args.output, args.count)


if __name__ == "__main__":
    main()
