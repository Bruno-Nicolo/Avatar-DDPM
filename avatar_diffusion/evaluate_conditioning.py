"""Check how face color and shape respond to changes in the prompt."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.attribute_probe import load_probe, accuracy, load_split
from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes, split_names
from avatar_diffusion.images import to_pil
from avatar_diffusion.sample_conditional import load_model, sample_prompt
from avatar_diffusion.training_metrics import memory_usage


# Use the same data paths and seeds for every comparison.
MANIFEST = Path("data/prepared/manifest.json")
DATA_ROOT = Path("data/raw/cartoonset10k")
SELECTION_SEED = 42
GENERATION_SEEDS = tuple(range(8))
OOD_PROMPTS_PER_PAIR = 16


def choose_prompts(manifest: dict, data_root: Path, seed: int, ordinary: int, per_ood_pair: int, split: str = "test"):
    """Choose fixed prompts from validation, or from test and unseen combinations."""
    if split not in ("validation", "test"):
        raise ValueError("Prompt split must be validation or test")
    # A local seed keeps prompt selection repeatable.
    rng = random.Random(seed)
    selected = [(split, name) for name in rng.sample(split_names(manifest, split), ordinary)]
    if split == "validation":
        return selected

    # Test mode also checks color-shape pairs excluded from training.
    heldout = [tuple(pair) for pair in manifest["split"]["heldout_pairs"]]
    ood_by_pair = defaultdict(list)
    for name in split_names(manifest, "compositional_ood"):
        attrs = read_attributes((data_root / name).with_suffix(".csv"))
        ood_by_pair[attrs["face_color"], attrs["face_shape"]].append(name)
    if set(ood_by_pair) != set(heldout):
        raise ValueError("OOD split differs from held-out pairs")
    for color, shape in heldout:
        selected.extend((f"ood_{color}_{shape}", name)
                        for name in rng.sample(ood_by_pair[color, shape], per_ood_pair))
    return selected


def alternate(value: int, count: int, other: int, pairs: set[tuple[int, int]], field: str):
    """Choose an edited color or shape that has a matching pair in training."""
    for distance in range(1, count):
        candidate = (value + distance) % count
        pair = (candidate, other) if field == "face_color" else (other, candidate)
        if pair in pairs:
            return candidate
    raise ValueError(f"No in-distribution {field} edit available")


def save_examples(rows: list[dict], images: torch.Tensor, targets: list[torch.Tensor], path: Path):
    """Save a grid of real images, generated images and prompt edits."""
    picked = []
    for group in dict.fromkeys(row["group"] for row in rows):
        picked.extend([index for index, row in enumerate(rows)
                       if row["group"] == group and row["seed"] == rows[0]["seed"]][:4])
    columns, cell_width, cell_height = 5, 104, 120
    sheet = Image.new("RGB", (columns * cell_width, (len(picked) + 1) * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    seed, next_seed = rows[0]["seed"], rows[0]["next_seed"]
    for col, heading in enumerate(("real", f"prompt s{seed}", "color edit", "shape edit", f"prompt s{next_seed}")):
        draw.text((col * cell_width, 4), heading, fill="black")
    for row_number, index in enumerate(picked, 1):
        row = rows[index]
        offset = 4 * index
        sequence = (targets[index], images[offset], images[offset + 2], images[offset + 3], images[offset + 1])
        for col, image in enumerate(sequence):
            sheet.paste(to_pil(image).resize((96, 96), Image.Resampling.NEAREST),
                        (col * cell_width, row_number * cell_height))
        draw.text((0, row_number * cell_height + 99),
                  f"{row['group']} c{row['requested']['face_color']} s{row['requested']['face_shape']}",
                  fill="black")
    sheet.save(path)


def summarize(group_rows):
    """Average the scores while keeping prompt counts separate from seed counts."""
    n = len(group_rows)

    def average(key):
        return sum(row[key] for row in group_rows) / n

    return {"prompts": len({r["image"] for r in group_rows}), "seed_pairs": n,
            "unique_samples": 3 * n,
            "color_edit_success_rate": average("color_edit_success"),
            "shape_edit_success_rate": average("shape_edit_success"),
            "color_edit_preserves_shape": average("color_edit_preserves_shape"),
            "shape_edit_preserves_color": average("shape_edit_preserves_color"),
            "original_color_accuracy": sum(sum(r["original_color_correct"]) for r in group_rows) / (2 * n),
            "original_shape_accuracy": sum(sum(r["original_shape_correct"]) for r in group_rows) / (2 * n),
            "color_edit_target_accuracy": average("color_edit_correct"),
            "shape_edit_target_accuracy": average("shape_edit_correct"),
            "color_edit_prediction_change_rate": average("color_edit_changes_prediction"),
            "shape_edit_prediction_change_rate": average("shape_edit_changes_prediction"),
            "mean_color_edit_rmse": average("color_edit_rmse"),
            "mean_shape_edit_rmse": average("shape_edit_rmse"),
            "mean_seed_change_rmse": average("seed_change_rmse"),
            "original_predicted_color_counts": {
                str(value): sum(r["predicted"][0]["face_color"] == value for r in group_rows)
                for value in range(11)},
            "original_predicted_shape_counts": {
                str(value): sum(r["predicted"][0]["face_shape"] == value for r in group_rows)
                for value in range(7)}}


@torch.no_grad()
def score_samples(probe, images, rows):
    """Add attribute scores and pixel distances to each prompt case."""
    color_logits, shape_logits = [], []
    for batch in images.split(128):
        color, shape = probe(batch)
        color_logits.append(color)
        shape_logits.append(shape)
    colors = torch.cat(color_logits).argmax(1)
    shapes = torch.cat(shape_logits).argmax(1)

    for index, row in enumerate(rows):
        offset = index * 4
        # Each case stores: original, next seed, color edit, shape edit.
        row["predicted"] = [
            {"face_color": int(colors[offset + j]), "face_shape": int(shapes[offset + j])}
            for j in range(4)
        ]
        original = row["predicted"][0]
        for name, position in (("color_edit", 2), ("shape_edit", 3), ("seed_change", 1)):
            # Divide squared error by four to measure pixels on the [0, 1] scale.
            row[f"{name}_rmse"] = ((images[offset] - images[offset + position]).square().mean() / 4).sqrt().item()

        for attribute, other, position in (("color", "shape", 2), ("shape", "color", 3)):
            field, other_field = f"face_{attribute}", f"face_{other}"
            edited = row["predicted"][position]
            row[f"original_{attribute}_correct"] = [
                prediction[field] == row["requested"][field] for prediction in row["predicted"][:2]
            ]
            row[f"{attribute}_edit_correct"] = edited[field] == row[f"edited_{attribute}"]
            row[f"{attribute}_edit_preserves_{other}"] = edited[other_field] == original[other_field]
            # Count success when the edit reaches a target different from the original prediction.
            row[f"{attribute}_edit_success"] = (
                row[f"{attribute}_edit_correct"] and original[field] != row[f"edited_{attribute}"]
            )
            row[f"{attribute}_edit_changes_prediction"] = edited[field] != original[field]


def evaluate(checkpoint: Path, probe_path: Path, manifest_path: Path, data_root: Path,
             output: Path, ordinary: int = 32, per_ood_pair: int = 16, selection_seed: int = 42,
             split: str = "validation", seeds: tuple[int, ...] = tuple(range(8))):
    if ordinary < 1 or per_ood_pair < 1:
        raise ValueError("Prompt counts must be positive")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least two distinct generation seeds")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    manifest = json.loads(manifest_path.read_text())
    model, vocabulary, saved = load_model(checkpoint)
    probe, probe_snapshot = load_probe(probe_path)

    # Check the judge on real images before interpreting its generated-image scores.
    real_accuracy = {}
    for real_split in (("validation",) if split == "validation" else ("test", "compositional_ood")):
        images, labels = load_split(manifest, data_root, real_split)
        real_accuracy[real_split] = accuracy(probe, images, labels)
        if real_split == "compositional_ood":
            for color, shape in manifest["split"]["heldout_pairs"]:
                matches = (labels[:, 0] == color) & (labels[:, 1] == shape)
                real_accuracy[f"ood_{color}_{shape}"] = accuracy(probe, images[matches], labels[matches])
    train_attributes = [read_attributes((data_root / name).with_suffix(".csv"))
                        for name in saved["training_images"]]
    train_pairs = {(attrs["face_color"], attrs["face_shape"]) for attrs in train_attributes}
    selected = choose_prompts(manifest, data_root, selection_seed, ordinary, per_ood_pair, split)
    rows, generations, targets = [], [], []
    total_cases = len(selected) * len(seeds)
    started = time.perf_counter()
    for group, name in selected:
        attrs = read_attributes((data_root / name).with_suffix(".csv"))
        color = alternate(attrs["face_color"], 11, attrs["face_shape"], train_pairs, "face_color")
        shape = alternate(attrs["face_shape"], 7, attrs["face_color"], train_pairs, "face_shape")
        color_attrs, shape_attrs = attrs.copy(), attrs.copy()
        color_attrs["face_color"], shape_attrs["face_shape"] = color, shape
        captions = [caption_from_attributes(item) for item in (attrs, color_attrs, shape_attrs)]
        target = torch.from_numpy(load_normalized_image(data_root / name))
        cache = {}

        for index, seed in enumerate(seeds):
            next_seed = seeds[(index + 1) % len(seeds)]
            # Change one attribute at a time, using the same noise as the original.
            requests = ((captions[0], seed), (captions[0], next_seed),
                        (captions[1], seed), (captions[2], seed))
            for prompt, sample_seed in requests:
                key = (prompt, sample_seed)
                if key not in cache:
                    cache[key] = sample_prompt(model, vocabulary, prompt, sample_seed)
                generations.append(cache[key])
            targets.append(target)
            rows.append({"group": group, "image": name, "seed": seed, "next_seed": next_seed,
                         "requested": {"face_color": attrs["face_color"], "face_shape": attrs["face_shape"]},
                         "edited_color": color, "edited_shape": shape, "captions": captions})
            if len(rows) % 8 == 0:
                print(f"generated {len(rows)}/{total_cases} prompt sets", flush=True)
    sampling_seconds = time.perf_counter() - started

    images = torch.stack(generations)
    score_samples(probe, images, rows)

    groups = list(dict.fromkeys(row["group"] for row in rows))
    result = {"checkpoint": str(checkpoint), "attribute_probe": str(probe_path),
              "manifest": str(manifest_path), "training_steps": saved["step"],
              "training_examples_seen": saved["examples_seen"], "selection_seed": selection_seed,
              "generation_seeds": list(seeds), "split": split, "heldout_pairs": manifest["split"]["heldout_pairs"],
              "attribute_probe_selected_epoch": probe_snapshot["selected_epoch"],
              "attribute_probe_validation": probe_snapshot["validation"],
              "real_accuracy": real_accuracy,
              "generated": {group: summarize([row for row in rows if row["group"] == group]) for group in groups},
              "train_majority_reference": {
                  field: max(range(count), key=lambda value: sum(a[field] == value for a in train_attributes))
                  for field, count in (("face_color", 11), ("face_shape", 7))},
              "sampling_seconds": sampling_seconds,
              "seconds_per_sample": sampling_seconds / (len(rows) * 3),
              "model_parameters": sum(p.numel() for p in model.parameters()),
              "attribute_probe_parameters": sum(p.numel() for p in probe.parameters()),
              **memory_usage(torch.device("cpu")), "rows": rows}
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.save(images, output / "samples.pt")
    save_examples(rows, images, targets, output / "examples.png")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Conditional model to evaluate")
    parser.add_argument("--probe", type=Path, required=True, help="Trained color and shape judge")
    parser.add_argument("--output", type=Path, required=True, help="Directory for this evaluation")
    parser.add_argument("--ordinary", type=int, default=32, help="Number of validation or ordinary test prompts")
    parser.add_argument("--split", choices=("validation", "test"), default="validation",
                        help="Test mode also checks unseen color-shape pairs")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.probe, MANIFEST, DATA_ROOT,
             args.output, args.ordinary, OOD_PROMPTS_PER_PAIR, SELECTION_SEED,
             args.split, GENERATION_SEEDS)


if __name__ == "__main__":
    main()
