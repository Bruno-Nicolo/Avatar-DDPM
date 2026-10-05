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

from avatar_diffusion.attribute_probe import AttributeProbe, accuracy, load_split, split_names
from avatar_diffusion.captions import CAPTION_STYLES, caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes, validate_preprocessing
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.sample_conditional import load_model, sample_prompt
from avatar_diffusion.training_metrics import memory_usage


def choose_prompts(manifest: dict, data_root: Path, seed: int, ordinary: int, per_ood_pair: int,
                   excluded: set[str] | None = None):
    """Select reproducible random IDs, balanced across the two held-out pairs."""
    rng = random.Random(seed)
    excluded = excluded or set()
    ordinary_pool = [name for name in split_names(manifest, "test") if name not in excluded]
    selected = [("ordinary_test", name) for name in rng.sample(ordinary_pool, ordinary)]
    heldout = [tuple(pair) for pair in manifest["split"]["heldout_pairs"]]
    ood_by_pair = defaultdict(list)
    for name in split_names(manifest, "compositional_ood"):
        if name in excluded:
            continue
        attrs = read_attributes((data_root / name).with_suffix(".csv"))
        ood_by_pair[attrs["face_color"], attrs["face_shape"]].append(name)
    if set(ood_by_pair) != set(heldout):
        raise ValueError("OOD split differs from held-out pairs")
    for color, shape in heldout:
        selected.extend((f"ood_{color}_{shape}", name)
                        for name in rng.sample(ood_by_pair[color, shape], per_ood_pair))
    return selected


def alternate(value: int, count: int, other: int, pairs: set[tuple[int, int]], field: str,
              policy: str = "adjacent"):
    """Choose a training-seen single-attribute edit, nearest cyclically or farthest in index."""
    candidates = [candidate for candidate in range(count) if candidate != value and
                  ((candidate, other) if field == "face_color" else (other, candidate)) in pairs]
    if not candidates:
        raise ValueError(f"No in-distribution {field} edit available")
    if policy == "adjacent":
        return min(candidates, key=lambda candidate: (candidate - value) % count)
    if policy == "distant":
        return max(candidates, key=lambda candidate: abs(candidate - value))
    raise ValueError(f"Unknown edit policy: {policy}")


@torch.no_grad()
def validation_caption_effect(model, dataset: AvatarDataset, seed: int = 10_042):
    """Compare fixed-corruption noise MSE with captions cycled over the whole split.

    Each image receives the previous image's caption, including across batch
    boundaries. Distinct source images can still have identical caption text.
    """
    if len(dataset) < 2:
        raise ValueError("Caption cycling requires at least two validation images")
    correct_error = shuffled_error = 0.0
    pixels = 0
    for start in range(0, len(dataset), 16):
        batch = [dataset[index] for index in range(start, min(start + 16, len(dataset)))]
        clean, ids, valid = (torch.stack([item[field] for item in batch]) for field in range(3))
        context = model.denoiser.encode_text(ids, valid)
        shifted_ids, shifted_valid = (
            torch.stack([dataset.encoded[(index - 1) % len(dataset)][field]
                         for index in range(start, start + len(batch))])
            for field in range(2)
        )
        shifted = model.denoiser.encode_text(shifted_ids, shifted_valid)
        steps, noises = [], []
        for index in range(start, start + len(batch)):
            generator = torch.Generator().manual_seed(seed + index)
            steps.append(torch.randint(len(model.betas), (1,), generator=generator))
            noises.append(torch.randn(clean.shape[1:], generator=generator))
        timesteps, noise = torch.cat(steps), torch.stack(noises)
        corrupted = model.noisy_image(clean, timesteps, noise)
        correct_error += (model.predict(corrupted, timesteps, context) - noise).square().double().sum().item()
        shuffled_error += (model.predict(corrupted, timesteps, shifted) - noise).square().double().sum().item()
        pixels += noise.numel()
    return {"validation_images": len(dataset), "corruption_seed": seed,
            "caption_permutation": "previous_image_in_sorted_validation_split",
            "correct_caption_noise_mse": correct_error / pixels,
            "shuffled_caption_noise_mse": shuffled_error / pixels,
            "shuffled_to_correct_mse_ratio": shuffled_error / correct_error}


def _pixels(image: torch.Tensor) -> Image.Image:
    array = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(array)


def save_examples(rows: list[dict], images: torch.Tensor, targets: list[torch.Tensor], path: Path):
    """Show source avatars and paired generations for the first four prompts per group."""
    picked = []
    for group in dict.fromkeys(row["group"] for row in rows):
        picked.extend([index for index, row in enumerate(rows) if row["group"] == group][:4])
    columns, cell_width, cell_height = 5, 104, 120
    sheet = Image.new("RGB", (columns * cell_width, (len(picked) + 1) * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    for col, heading in enumerate(("real", "prompt s0", "color edit", "shape edit", "prompt s1")):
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


def verify_probe_manifest(manifest: dict, probe_manifest: dict, probe_hash: str):
    """Allow a training-only pilot subset with the same untouched test/OOD records."""
    if validate_preprocessing(manifest.get("preprocessing")) != validate_preprocessing(probe_manifest.get("preprocessing")):
        raise ValueError("Model and attribute probe resolutions differ")
    if manifest == probe_manifest:
        return
    pilot = manifest.get("pilot_subset")
    if pilot is None or pilot["source_manifest_sha256"] != probe_hash:
        raise ValueError("Attribute probe and model use unrelated manifests")
    original = {row["image"]: row["split"] for row in probe_manifest["records"]}
    selected = {row["image"]: row["split"] for row in manifest["records"]}
    if any(original.get(name) != split for name, split in selected.items()):
        raise ValueError("Pilot manifest changed source split assignments")
    for split in ("test", "compositional_ood"):
        source_ids = {name for name, value in original.items() if value == split}
        pilot_ids = {name for name, value in selected.items() if value == split}
        if source_ids != pilot_ids:
            raise ValueError("Pilot manifest changed held-out evaluation records")


def evaluate(checkpoint: Path, probe_path: Path, manifest_path: Path, data_root: Path,
             output: Path, ordinary: int = 32, per_ood_pair: int = 16, selection_seed: int = 42,
             probe_manifest_path: Path | None = None, validation_only: bool = False,
             exclude_metrics: tuple[Path, ...] = (), color_edit: str = "adjacent",
             shape_edit: str = "adjacent"):
    if ordinary < 1 or (not validation_only and per_ood_pair < 1):
        raise ValueError("Prompt counts must be positive")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    model, vocabulary, saved = load_model(checkpoint)
    probe_snapshot = torch.load(probe_path, map_location="cpu", weights_only=True)
    probe_manifest_path = probe_manifest_path or manifest_path
    probe_manifest_bytes = probe_manifest_path.read_bytes()
    probe_hash = hashlib.sha256(probe_manifest_bytes).hexdigest()
    if saved["config"]["manifest_sha256"] != manifest_hash or probe_snapshot["manifest_sha256"] != probe_hash:
        raise ValueError("Model or attribute probe manifest differs from its saved configuration")
    verify_probe_manifest(manifest, json.loads(probe_manifest_bytes), probe_hash)
    size = validate_preprocessing(manifest.get("preprocessing"))
    if size != model.denoiser.image_size:
        raise ValueError("Model and manifest resolutions differ")
    probe = AttributeProbe(size).eval()
    probe.load_state_dict(probe_snapshot["model"])
    fields = CAPTION_STYLES[saved["config"]["text"].get("caption_style", "full")]
    validation = AvatarDataset(manifest_path, data_root, "validation", vocabulary=vocabulary, caption_fields=fields)
    caption_effect = validation_caption_effect(model, validation)
    real_accuracy = {}
    measured_splits = ("validation",) if validation_only else ("test", "compositional_ood")
    for split in measured_splits:
        images, labels = load_split(manifest, data_root, split)
        real_accuracy[split] = accuracy(probe, images, labels)
        if split == "compositional_ood":
            for color, shape in manifest["split"]["heldout_pairs"]:
                matches = (labels[:, 0] == color) & (labels[:, 1] == shape)
                real_accuracy[f"ood_{color}_{shape}"] = accuracy(probe, images[matches], labels[matches])
    train_pairs = {(attrs["face_color"], attrs["face_shape"])
                   for name in split_names(manifest, "train")
                   for attrs in (read_attributes((data_root / name).with_suffix(".csv")),)}
    excluded = {row["image"] for path in exclude_metrics
                for row in json.loads(path.read_text())["rows"]}
    if validation_only:
        selected = [("validation", name) for name in random.Random(selection_seed).sample(
            split_names(manifest, "validation"), ordinary)]
    else:
        selected = choose_prompts(manifest, data_root, selection_seed, ordinary, per_ood_pair, excluded)
    rows, generations, targets = [], [], []
    started = time.perf_counter()
    for index, (group, name) in enumerate(selected):
        attrs = read_attributes((data_root / name).with_suffix(".csv"))
        color = alternate(attrs["face_color"], 11, attrs["face_shape"], train_pairs,
                          "face_color", color_edit)
        shape = alternate(attrs["face_shape"], 7, attrs["face_color"], train_pairs,
                          "face_shape", shape_edit)
        color_attrs, shape_attrs = attrs.copy(), attrs.copy()
        color_attrs["face_color"], shape_attrs["face_shape"] = color, shape
        captions = [caption_from_attributes(item, fields) for item in (attrs, color_attrs, shape_attrs)]
        # Four images per ID: two seeds for the original; same first seed for each edit.
        for prompt, seed in ((captions[0], 0), (captions[0], 1), (captions[1], 0), (captions[2], 0)):
            generations.append(sample_prompt(model, vocabulary, prompt, seed))
        targets.append(torch.from_numpy(load_normalized_image(data_root / name, size)))
        rows.append({"group": group, "image": name,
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
        row["color_edit_changes_prediction"] = row["predicted"][2]["face_color"] != row["predicted"][0]["face_color"]
        row["shape_edit_changes_prediction"] = row["predicted"][3]["face_shape"] != row["predicted"][0]["face_shape"]

    def summarize(group_rows):
        n = len(group_rows)
        return {"prompts": n, "samples": 4 * n,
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
    groups = list(dict.fromkeys(row["group"] for row in rows))
    result = {"checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "attribute_probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
              "manifest_sha256": manifest_hash, "probe_manifest_sha256": probe_hash,
              "selection_seed": selection_seed, "excluded_source_ids": len(excluded),
              "color_edit": color_edit, "shape_edit": shape_edit,
              "generation_seeds": [0, 1], "heldout_pairs": manifest["split"]["heldout_pairs"],
              "selection_split": "validation" if validation_only else "ordinary_test_and_compositional_ood",
              "attribute_probe_selected_epoch": probe_snapshot["selected_epoch"],
              "attribute_probe_validation": probe_snapshot["validation"],
              "validation_caption_effect": caption_effect,
              "real_accuracy": real_accuracy,
              "generated": {group: summarize([row for row in rows if row["group"] == group]) for group in groups},
              "sampling_seconds": sampling_seconds,
              "seconds_per_sample": sampling_seconds / len(images),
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
    parser.add_argument("--probe-manifest", type=Path, help="Original manifest used to fit the judge when evaluating a pilot subset")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/conditioning-evaluation"))
    parser.add_argument("--ordinary", type=int, default=32)
    parser.add_argument("--per-ood-pair", type=int, default=16)
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--validation-only", action="store_true", help="Use held-out validation prompts for development checks")
    parser.add_argument("--color-edit", choices=("adjacent", "distant"), default="adjacent",
                        help="Choose the next or most distant seen face-color variant")
    parser.add_argument("--shape-edit", choices=("adjacent", "distant"), default="adjacent",
                        help="Choose the next or most distant seen face-shape variant")
    parser.add_argument("--exclude-metrics", type=Path, action="append", default=[],
                        help="Exclude source IDs already inspected in a previous evaluation JSON")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.probe, args.manifest, args.data_root,
             args.output, args.ordinary, args.per_ood_pair, args.selection_seed,
             args.probe_manifest, args.validation_only, tuple(args.exclude_metrics),
             args.color_edit, args.shape_edit)


if __name__ == "__main__":
    main()
