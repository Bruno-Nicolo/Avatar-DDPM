"""Select two face shapes at one color for a tiny text-control overfit check."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import read_attributes


def prepare(source_manifest: Path, data_root: Path, output: Path, vocabulary_path: Path,
            color: int = 6, shapes: tuple[int, int] = (0, 5), per_shape: int = 2):
    """Keep the lexically first records in each source split and fit text on train only."""
    if len(set(shapes)) != 2 or per_shape < 1:
        raise ValueError("Choose two distinct shapes and at least one image per shape")
    source_bytes = source_manifest.read_bytes()
    source = json.loads(source_bytes)
    groups = {(split, shape): [] for split in ("train", "validation") for shape in shapes}
    for row in source["records"]:
        if row["split"] not in ("train", "validation"):
            continue
        attrs = read_attributes((data_root / row["image"]).with_suffix(".csv"))
        key = row["split"], attrs["face_shape"]
        if attrs["face_color"] == color and key in groups:
            groups[key].append(row["image"])
    if any(len(names) < per_shape for names in groups.values()):
        raise ValueError("Insufficient examples for the requested color and shapes")
    chosen = {key: sorted(names)[:per_shape] for key, names in groups.items()}
    selected = {name for names in chosen.values() for name in names}
    tiny = copy.deepcopy(source)
    tiny["records"] = [row for row in source["records"]
                       if row["split"] not in ("train", "validation") or row["image"] in selected]
    tiny["shape_overfit"] = {"source_manifest_sha256": hashlib.sha256(source_bytes).hexdigest(),
                             "color": color, "shapes": list(shapes), "per_shape_per_split": per_shape,
                             "selection": "lexically_first_source_ids"}
    train_names = sorted(name for (split, _), names in chosen.items() if split == "train" for name in names)
    vocabulary = Vocabulary.from_training_captions(
        caption_from_attributes(read_attributes((data_root / name).with_suffix(".csv")),
                                ("face_color", "face_shape")) for name in train_names)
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
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_manifest, args.data_root, args.output, args.vocab,
                             args.color, tuple(args.shapes), args.per_shape), indent=2))


if __name__ == "__main__":
    main()
