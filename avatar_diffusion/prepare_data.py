"""Prepare the Cartoon Set split and training-only vocabulary.

Run from the repository root with ``python -m avatar_diffusion.prepare_data``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import (
    AvatarRecord,
    IMAGE_SIZE,
    MIN_OOD_EXAMPLES,
    SPLIT_SEED,
    load_split,
)


def create_manifest(
    records: list[AvatarRecord], heldout: list[tuple[int, int]], assignments: dict[str, str]
) -> dict:
    """Build the saved split and preprocessing description."""

    return {
        "version": 1,
        "preprocessing": {
            "image_size": IMAGE_SIZE,
            "color_mode": "RGB",
            "transparent_background": "white",
            "resize": "Pillow LANCZOS",
            "normalization": "float32 CHW; pixel / 127.5 - 1",
        },
        "split": {
            "seed": SPLIT_SEED,
            "minimum_ood_examples": MIN_OOD_EXAMPLES,
            "heldout_attributes": ["face_color", "face_shape"],
            "heldout_pairs": [list(pair) for pair in heldout],
            "in_distribution_fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
        },
        "records": [
            {
                "image": record.image,
                "split": assignments[record.id],
            }
            for record in records
        ],
    }


def prepare(data_root: Path, output: Path) -> dict:
    """Validate metadata and save the split and training-only vocabulary."""

    records, heldout, assignments = load_split(data_root)
    vocabulary = Vocabulary.from_training_captions(
        caption_from_attributes(record.attributes)
        for record in records if assignments[record.id] == "train"
    )

    manifest = create_manifest(records, heldout, assignments)
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    (output / "vocab.json").write_text(
        json.dumps({"max_length": vocabulary.max_length, "tokens": list(vocabulary.tokens)}, indent=2) + "\n",
        encoding="utf-8",
    )

    pair_counts = Counter(
        (record.attributes["face_color"], record.attributes["face_shape"])
        for record in records
    )
    return {
        "split_counts": dict(sorted(Counter(assignments.values()).items())),
        "vocabulary_size": len(vocabulary.tokens),
        "max_length_with_bos_eos": vocabulary.max_length,
        "heldout_pairs": [
            {"face_color": color, "face_shape": shape, "examples": pair_counts[color, shape]}
            for color, shape in heldout
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    summary = prepare(args.data_root, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
