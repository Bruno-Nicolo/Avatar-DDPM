"""Measure face-color and face-shape control on ordinary and compositional prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.attribute_probe import load_probe, accuracy, load_split, split_names
from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.sample_conditional import load_model, load_reference_model, sample_prompt
from avatar_diffusion.training_metrics import memory_usage


def choose_prompts(manifest: dict, data_root: Path, seed: int, ordinary: int, per_ood_pair: int, split: str = "test"):
    """Select reproducible random IDs, balanced across the two held-out pairs."""
    if split not in ("validation", "test"):
        raise ValueError("Prompt split must be validation or test")
    rng = random.Random(seed)
    selected = [(split, name) for name in rng.sample(split_names(manifest, split), ordinary)]
    if split == "validation":
        return selected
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
    """Pick the next single-attribute variant whose pair occurs in training."""
    for distance in range(1, count):
        candidate = (value + distance) % count
        pair = (candidate, other) if field == "face_color" else (other, candidate)
        if pair in pairs:
            return candidate
    raise ValueError(f"No in-distribution {field} edit available")


def _pixels(image: torch.Tensor) -> Image.Image:
    array = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array)


def save_examples(rows: list[dict], images: torch.Tensor, targets: list[torch.Tensor], path: Path):
    """Show source avatars and paired generations for the first four prompts per group."""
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
            sheet.paste(_pixels(image).resize((96, 96), Image.Resampling.NEAREST),
                        (col * cell_width, row_number * cell_height))
        draw.text((0, row_number * cell_height + 99),
                  f"{row['group']} c{row['requested']['face_color']} s{row['requested']['face_shape']}",
                  fill="black")
    sheet.save(path)


def summarize(group_rows):
    """Aggregate paired interventions without counting seeds as distinct prompts."""
    n = len(group_rows)
    return {"prompts": len({r["image"] for r in group_rows}), "seed_pairs": n,
            "unique_samples": 3 * n,
            "color_edit_success_rate": sum(r["color_edit_success"] for r in group_rows) / n,
            "shape_edit_success_rate": sum(r["shape_edit_success"] for r in group_rows) / n,
            "color_edit_preserves_shape": sum(r["color_edit_preserves_shape"] for r in group_rows) / n,
            "shape_edit_preserves_color": sum(r["shape_edit_preserves_color"] for r in group_rows) / n,
            "original_color_accuracy": sum(sum(r["original_color_correct"]) for r in group_rows) / (2 * n),
            "original_shape_accuracy": sum(sum(r["original_shape_correct"]) for r in group_rows) / (2 * n),
            "color_edit_target_accuracy": sum(r["color_edit_correct"] for r in group_rows) / n,
            "shape_edit_target_accuracy": sum(r["shape_edit_correct"] for r in group_rows) / n,
            "color_edit_prediction_change_rate": sum(r["color_edit_changes_prediction"] for r in group_rows) / n,
            "shape_edit_prediction_change_rate": sum(r["shape_edit_changes_prediction"] for r in group_rows) / n,
            "mean_color_edit_rmse": sum(r["color_edit_rmse"] for r in group_rows) / n,
            "mean_shape_edit_rmse": sum(r["shape_edit_rmse"] for r in group_rows) / n,
            "mean_seed_change_rmse": sum(r["seed_change_rmse"] for r in group_rows) / n,
            "original_predicted_color_counts": {
                str(value): sum(r["predicted"][0]["face_color"] == value for r in group_rows)
                for value in range(11)},
            "original_predicted_shape_counts": {
                str(value): sum(r["predicted"][0]["face_shape"] == value for r in group_rows)
                for value in range(7)}}


def evaluate(checkpoint: Path, probe_path: Path, manifest_path: Path, data_root: Path,
             output: Path, ordinary: int = 32, per_ood_pair: int = 16, selection_seed: int = 42,
             split: str = "validation", seeds: tuple[int, ...] = tuple(range(8)),
             reference: bool = False, reference_probe: bool = False):
    if ordinary < 1 or per_ood_pair < 1:
        raise ValueError("Prompt counts must be positive")
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Supply at least two distinct generation seeds")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    loader = load_reference_model if reference else load_model
    model, vocabulary, saved = loader(checkpoint)
    probe_snapshot = torch.load(probe_path, map_location="cpu", weights_only=True)
    if saved["config"]["manifest_sha256"] != manifest_hash or probe_snapshot["manifest_sha256"] != manifest_hash:
        raise ValueError("Model, attribute probe, and manifest must use the same split")
    probe = load_probe(probe_path, reference=reference_probe)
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
    selected = [(group, name, seed, seeds[(i + 1) % len(seeds)])
                for group, name in selected for i, seed in enumerate(seeds)]
    rows, generations, targets = [], [], []
    started = time.perf_counter()
    cache = {}
    for index, (group, name, seed, next_seed) in enumerate(selected):
        attrs = read_attributes((data_root / name).with_suffix(".csv"))
        color = alternate(attrs["face_color"], 11, attrs["face_shape"], train_pairs, "face_color")
        shape = alternate(attrs["face_shape"], 7, attrs["face_color"], train_pairs, "face_shape")
        color_attrs, shape_attrs = attrs.copy(), attrs.copy()
        color_attrs["face_color"], shape_attrs["face_shape"] = color, shape
        captions = [caption_from_attributes(item) for item in (attrs, color_attrs, shape_attrs)]
        # Pair each attribute edit with the complete noise stream of its original.
        if index % len(seeds) == 0:
            cache.clear()
        for prompt, sample_seed in ((captions[0], seed), (captions[0], next_seed),
                                    (captions[1], seed), (captions[2], seed)):
            key = (prompt, sample_seed)
            if key not in cache:
                cache[key] = sample_prompt(model, vocabulary, prompt, sample_seed)
            generations.append(cache[key])
        targets.append(torch.from_numpy(load_normalized_image(data_root / name)))
        rows.append({"group": group, "image": name, "seed": seed, "next_seed": next_seed,
                     "requested": {"face_color": attrs["face_color"], "face_shape": attrs["face_shape"]},
                     "edited_color": color, "edited_shape": shape, "captions": captions})
        if (index + 1) % 8 == 0:
            print(f"generated {index + 1}/{len(selected)} prompt sets", flush=True)
    sampling_seconds = time.perf_counter() - started
    images = torch.stack(generations)
    with torch.no_grad():
        color_logits, shape_logits = [], []
        for batch in images.split(128):
            color, shape = probe(batch)
            color_logits.append(color)
            shape_logits.append(shape)
        color_predictions = torch.cat(color_logits).argmax(1)
        shape_predictions = torch.cat(shape_logits).argmax(1)
    for index, row in enumerate(rows):
        offset = index * 4
        color_target = row["requested"]["face_color"]
        shape_target = row["requested"]["face_shape"]
        row["predicted"] = [
            {"face_color": int(color_predictions[offset + j]),
             "face_shape": int(shape_predictions[offset + j])}
            for j in range(4)
        ]
        row["color_edit_rmse"] = ((images[offset] - images[offset + 2]).square().mean() / 4).sqrt().item()
        row["shape_edit_rmse"] = ((images[offset] - images[offset + 3]).square().mean() / 4).sqrt().item()
        row["seed_change_rmse"] = ((images[offset] - images[offset + 1]).square().mean() / 4).sqrt().item()
        row["original_color_correct"] = [prediction["face_color"] == color_target for prediction in row["predicted"][:2]]
        row["original_shape_correct"] = [prediction["face_shape"] == shape_target for prediction in row["predicted"][:2]]
        row["color_edit_correct"] = row["predicted"][2]["face_color"] == row["edited_color"]
        row["shape_edit_correct"] = row["predicted"][3]["face_shape"] == row["edited_shape"]
        row["color_edit_preserves_shape"] = row["predicted"][2]["face_shape"] == row["predicted"][0]["face_shape"]
        row["shape_edit_preserves_color"] = row["predicted"][3]["face_color"] == row["predicted"][0]["face_color"]
        row["color_edit_success"] = row["color_edit_correct"] and row["predicted"][0]["face_color"] != row["edited_color"]
        row["shape_edit_success"] = row["shape_edit_correct"] and row["predicted"][0]["face_shape"] != row["edited_shape"]
        row["color_edit_changes_prediction"] = row["predicted"][2]["face_color"] != row["predicted"][0]["face_color"]
        row["shape_edit_changes_prediction"] = row["predicted"][3]["face_shape"] != row["predicted"][0]["face_shape"]

    groups = list(dict.fromkeys(row["group"] for row in rows))
    result = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "training_config_sha256": hashlib.sha256(json.dumps(saved["config"], sort_keys=True).encode()).hexdigest(),
              "training_steps": saved["step"], "training_examples_seen": saved["examples_seen"],
              "attribute_probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
              "manifest_sha256": manifest_hash, "selection_seed": selection_seed,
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
    parser.add_argument("--checkpoint", type=Path, default=Path("data/runs/conditional-full/checkpoint.pt"))
    parser.add_argument("--probe", type=Path, default=Path("data/runs/attribute-probe/probe.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/conditioning-evaluation"))
    parser.add_argument("--ordinary", type=int, default=32)
    parser.add_argument("--per-ood-pair", type=int, default=16)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    parser.add_argument("--reference", action="store_true", help="Evaluate original SiLU checkpoints explicitly")
    parser.add_argument("--reference-probe", action="store_true", help="Explicitly use the original SiLU attribute judge")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.probe, args.manifest, args.data_root,
             args.output, args.ordinary, args.per_ood_pair, args.selection_seed,
             args.split, tuple(args.seeds), args.reference, args.reference_probe)


if __name__ == "__main__":
    main()
