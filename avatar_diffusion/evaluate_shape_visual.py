"""Prepare a fixed validation-only visual evaluation of same-seed shape edits."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import CAPTION_STYLES, caption_from_attributes
from avatar_diffusion.data import load_image, read_attributes
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.reproducibility import configure
from avatar_diffusion.sample_conditional import load_model, sample_prompt


def select_cases(manifest: dict, data_root: Path) -> tuple[list[dict], dict]:
    """Select one validation prompt and three training references per shape, seed 42."""
    train, validation = {shape: [] for shape in range(7)}, {shape: [] for shape in range(7)}
    pairs = set()
    attributes = {}
    for row in sorted(manifest["records"], key=lambda row: row["image"]):
        if row["split"] not in ("train", "validation"):
            continue
        attrs = read_attributes((data_root / row["image"]).with_suffix(".csv"))
        attributes[row["image"]] = attrs
        groups = train if row["split"] == "train" else validation
        groups[attrs["face_shape"]].append(row["image"])
        if row["split"] == "train":
            pairs.add((attrs["face_color"], attrs["face_shape"]))
    rng = random.Random(42)
    cases, references = [], {}
    for shape in range(7):
        eligible = [name for name in validation[shape]
                    if any((attributes[name]["face_color"], target) in pairs
                           for target in range(7) if target != shape)]
        if not eligible or len(train[shape]) < 3:
            raise ValueError(f"Insufficient validation prompts or training references for shape {shape}")
        name = rng.choice(eligible)
        attrs = attributes[name]
        # Offset three is a fixed metadata rule, not a perceptual distance.
        target = next((shape + offset) % 7 for offset in (3, 4, 5, 6, 1, 2)
                      if (attrs["face_color"], (shape + offset) % 7) in pairs)
        edited = dict(attrs, face_shape=target)
        cases.append({"id": f"p{shape}", "image": name, "original_attributes": attrs,
                      "edited_attributes": edited, "edited_on_left": bool(rng.randrange(2))})
        references[str(shape)] = rng.sample(train[shape], 3)
    return cases, references


def _image(sample: torch.Tensor) -> Image.Image:
    pixels = ((sample.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels).resize((96, 96), Image.Resampling.NEAREST)


def save_pairs(rows: list[dict], samples: list[tuple], seed: int, path: Path, revealed: bool) -> None:
    """Render the same pairs with neutral IDs or requested shape annotations."""
    sheet = Image.new("RGB", (360, 40 + 140 * len(rows)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), "Same-seed pairs: inspect the face outline", fill="black")
    for index, (row, pair) in enumerate(zip(rows, samples)):
        top = 40 + index * 140
        original, edited = pair
        sequence = (edited, original) if row["edited_on_left"] else (original, edited)
        draw.text((8, top), f"{row['id']}-s{seed}", fill="black")
        for column, sample in enumerate(sequence):
            left = 8 + column * 176
            sheet.paste(_image(sample), (left, top + 20))
            label = "left" if column == 0 else "right"
            if revealed:
                is_edited = (column == 0) == row["edited_on_left"]
                attrs = row["edited_attributes"] if is_edited else row["original_attributes"]
                label = f"{'edited' if is_edited else 'original'}: shape {attrs['face_shape']}"
            draw.text((left, top + 118), label, fill="black")
    sheet.save(path)


def save_references(references: dict, data_root: Path, path: Path, image_size: int = 32) -> None:
    """Show three training examples per class, with source detail and model-input pixels."""
    sheet = Image.new("RGB", (672, 40 + 140 * 7), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), f"Training references: source 96 | model input {image_size} enlarged", fill="black")
    for shape in range(7):
        top = 40 + shape * 140
        draw.text((8, top), f"shape {shape}: {ATTRIBUTE_LABELS['face_shape'][shape]}", fill="black")
        for index, name in enumerate(references[str(shape)]):
            for column, size in enumerate((96, image_size)):
                image = load_image(data_root / name, size)
                if size == image_size:
                    image = image.resize((96, 96), Image.Resampling.NEAREST)
                sheet.paste(image, (8 + index * 224 + column * 108, top + 20))
    sheet.save(path)


def evaluate(checkpoint: Path, manifest_path: Path, data_root: Path, output: Path) -> dict:
    """Freeze prompts and references before sampling; save every pair for visual review."""
    configure(42, 4)
    model, vocabulary, saved = load_model(checkpoint)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_hash != saved["config"]["manifest_sha256"]:
        raise ValueError("Checkpoint and validation manifest differ")
    AvatarDataset(manifest_path, data_root, "validation")
    cases, references = select_cases(json.loads(manifest_bytes), data_root)
    fields = CAPTION_STYLES[saved["config"]["text"].get("caption_style", "full")]
    if fields is not None and "face_shape" not in fields:
        raise ValueError("Shape evaluation requires face_shape in captions")
    for row in cases:
        row["original_prompt"] = caption_from_attributes(row["original_attributes"], fields)
        row["edited_prompt"] = caption_from_attributes(row["edited_attributes"], fields)
    names = sorted({row["image"] for row in cases} | {name for group in references.values() for name in group})
    sources = {name: {"image_sha256": hashlib.sha256((data_root / name).read_bytes()).hexdigest(),
                      "metadata_sha256": hashlib.sha256((data_root / name).with_suffix(".csv").read_bytes()).hexdigest()}
               for name in names}
    selection = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                 "manifest_sha256": manifest_hash, "selection_seed": 42, "generation_seeds": [0, 1],
                 "split": "validation", "cases": cases, "training_references": references, "sources": sources}
    output.mkdir(parents=True, exist_ok=True)
    selection_path = output / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Output already contains a different visual evaluation selection")
    selection_path.write_text(json.dumps(selection, indent=2) + "\n")
    save_references(references, data_root, output / "references.png", model.denoiser.image_size)
    distances = []
    for seed in selection["generation_seeds"]:
        samples = []
        for row in cases:
            original = sample_prompt(model, vocabulary, row["original_prompt"], seed)
            edited = sample_prompt(model, vocabulary, row["edited_prompt"], seed)
            samples.append((original, edited))
            distances.append({"pair": f"{row['id']}-s{seed}",
                              "shape_edit_pixel_rmse": ((original - edited).square().mean() / 4).sqrt().item()})
        save_pairs(cases, samples, seed, output / f"blind-seed{seed}.png", False)
        save_pairs(cases, samples, seed, output / f"revealed-seed{seed}.png", True)
    result = {"pairs": len(distances), "mean_shape_edit_pixel_rmse":
              sum(row["shape_edit_pixel_rmse"] for row in distances) / len(distances), "rows": distances}
    (output / "pixel-metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("checkpoints/conditional-full-32x32-step5000/checkpoint.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/shape-visual-validation"))
    args = parser.parse_args()
    evaluate(args.checkpoint, args.manifest, args.data_root, args.output)


if __name__ == "__main__":
    main()
