"""Select two face shapes at one color for a tiny text-control overfit check."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS, HAIR_GROUPS
from avatar_diffusion.captions import CAPTION_STYLES, Vocabulary, caption_from_attributes
from avatar_diffusion.data import read_attributes


def matched_training_pairs(rows: list[tuple[str, dict]], shapes: tuple[int, int], count: int):
    """Pair shapes with identical hair group/color and absent glasses/facial hair."""
    hair_group = {variant: group for group, variants in HAIR_GROUPS.items() for variant in variants}
    no_glasses = ATTRIBUTE_LABELS["glasses"].index("no glasses")
    no_facial_hair = ATTRIBUTE_LABELS["facial_hair"].index("no facial hair")
    grouped = {}
    for name, attrs in rows:
        if attrs["glasses"] != no_glasses or attrs["facial_hair"] != no_facial_hair:
            continue
        key = hair_group[attrs["hair"]], attrs["hair_color"], attrs["face_shape"]
        grouped.setdefault(key, []).append((name, attrs))
    excluded = {"face_color", "face_shape", "hair", "hair_color", "facial_hair", "glasses"}
    candidates = []
    for group, color, shape in sorted(grouped):
        if shape != shapes[0]:
            continue
        for left_name, left_attrs in grouped[group, color, shapes[0]]:
            for right_name, right_attrs in grouped.get((group, color, shapes[1]), []):
                distance = sum(left_attrs[field] != right_attrs[field]
                               for field in left_attrs if field not in excluded)
                candidates.append((distance, group, color, left_name, right_name))
    chosen = []
    used_groups = set()
    for distance, group, color, left, right in sorted(candidates):
        if group in used_groups:
            continue
        chosen.append({"shape_0_image": left, "shape_1_image": right,
                       "hair_group": group, "hair_color": color,
                       "other_attribute_mismatches": distance})
        used_groups.add(group)
        if len(chosen) == count:
            return chosen
    raise ValueError("Insufficient distinct matched hair groups for both shapes")


def prepare(source_manifest: Path, data_root: Path, output: Path, vocabulary_path: Path,
            color: int = 6, shapes: tuple[int, int] = (0, 5), per_shape: int = 2,
            selection: str = "first", caption_style: str = "face-pair"):
    """Select fixed shape groups from train and validation, fitting text on train only."""
    if len(set(shapes)) != 2 or per_shape < 1:
        raise ValueError("Choose two distinct shapes and at least one image per shape")
    if selection not in ("first", "matched-hair"):
        raise ValueError("Unknown shape-overfit selection")
    if caption_style not in ("face-pair", "face-pair-hair"):
        raise ValueError("Tiny shape-overfit captions require face attributes")
    source_bytes = source_manifest.read_bytes()
    source = json.loads(source_bytes)
    groups = {(split, shape): [] for split in ("train", "validation") for shape in shapes}
    training_rows = []
    for row in source["records"]:
        if row["split"] not in ("train", "validation"):
            continue
        attrs = read_attributes((data_root / row["image"]).with_suffix(".csv"))
        key = row["split"], attrs["face_shape"]
        if attrs["face_color"] == color and key in groups:
            groups[key].append(row["image"])
            if row["split"] == "train":
                training_rows.append((row["image"], attrs))
    if any(len(names) < per_shape for names in groups.values()):
        raise ValueError("Insufficient examples for the requested color and shapes")
    chosen = {key: sorted(names)[:per_shape] for key, names in groups.items()}
    matched_pairs = None
    if selection == "matched-hair":
        matched_pairs = matched_training_pairs(training_rows, shapes, per_shape)
        chosen["train", shapes[0]] = [pair["shape_0_image"] for pair in matched_pairs]
        chosen["train", shapes[1]] = [pair["shape_1_image"] for pair in matched_pairs]
    selected = {name for names in chosen.values() for name in names}
    tiny = copy.deepcopy(source)
    tiny["records"] = [row for row in source["records"]
                       if row["split"] not in ("train", "validation") or row["image"] in selected]
    tiny["shape_overfit"] = {"source_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
                             "color": color, "shapes": list(shapes), "per_shape_per_split": per_shape,
                             "selection": selection}
    if matched_pairs is not None:
        tiny["shape_overfit"]["matched_training_pairs"] = matched_pairs
    train_names = sorted(name for (split, _), names in chosen.items() if split == "train" for name in names)
    vocabulary = Vocabulary.from_training_captions(
        (caption_from_attributes(read_attributes((data_root / name).with_suffix(".csv")),
                                CAPTION_STYLES[caption_style]) for name in train_names),
        fields=CAPTION_STYLES[caption_style])
    output.parent.mkdir(parents=True, exist_ok=True)
    vocabulary_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(tiny, indent=2) + "\n")
    vocabulary_path.write_text(json.dumps({"tokens": vocabulary.tokens,
                                           "max_length": vocabulary.max_length}, indent=2) + "\n")
    return {"selected": {f"{split}_shape_{shape}": names for (split, shape), names in chosen.items()},
            "manifest_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "vocabulary_size": len(vocabulary.tokens)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared/shape-overfit-manifest.json"))
    parser.add_argument("--vocab", type=Path, default=Path("data/prepared/shape-overfit-vocab.json"))
    parser.add_argument("--color", type=int, default=6)
    parser.add_argument("--shapes", type=int, nargs=2, default=(0, 5))
    parser.add_argument("--per-shape", type=int, default=2)
    parser.add_argument("--selection", choices=("first", "matched-hair"), default="first")
    parser.add_argument("--caption-style", choices=("face-pair", "face-pair-hair"), default="face-pair")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_manifest, args.data_root, args.output, args.vocab,
                             args.color, tuple(args.shapes), args.per_shape, args.selection,
                             args.caption_style), indent=2))


if __name__ == "__main__":
    main()
