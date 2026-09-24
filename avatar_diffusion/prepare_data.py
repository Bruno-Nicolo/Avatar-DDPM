"""Prepare the reproducible Cartoon Set 10k split and image preview.

Run from the repository root with ``python -m avatar_diffusion.prepare_data``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from avatar_diffusion.data import (
    ATTRIBUTE_VARIANTS,
    assign_splits,
    choose_heldout_combinations,
    discover_records,
    load_image,
    load_normalized_image,
)


ARCHIVE_SHA256 = "902145ad5096af10ca9ee200b648e2a60e8b6b83dd2f4dc5356817988be8ff43"
SEED = 42
IMAGE_SIZE = 32
MIN_OOD_EXAMPLES = 50


def verify_archive(archive: Path) -> None:
    """Check that the downloaded archive matches the published mirror checksum."""

    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_SHA256:
        raise ValueError(f"SHA-256 mismatch for {archive}")


def ensure_extracted(archive: Path) -> Path:
    """Extract the checked archive if its expected image and CSV files are absent."""

    data_root = archive.parent / "cartoonset10k"
    if len(list(data_root.glob("*.png"))) != 10_000 or len(list(data_root.glob("*.csv"))) != 10_000:
        with tarfile.open(archive, "r:gz") as source:
            source.extractall(archive.parent, filter="data")
    return data_root


def save_preview(data_root: Path, image_names: list[str], destination: Path) -> None:
    """Create a small sheet for checking resizing and transparent backgrounds."""

    scale = 5
    sheet = Image.new("RGB", (4 * IMAGE_SIZE * scale, 2 * IMAGE_SIZE * scale), "white")
    for index, image_name in enumerate(image_names[:8]):
        image = load_image(data_root / image_name, IMAGE_SIZE)
        image = image.resize((IMAGE_SIZE * scale, IMAGE_SIZE * scale), Image.Resampling.NEAREST)
        sheet.paste(image, ((index % 4) * IMAGE_SIZE * scale, (index // 4) * IMAGE_SIZE * scale))
    sheet.save(destination)


def prepare(archive: Path, output: Path) -> dict:
    """Write the manifest and summary used by the following project modules."""

    verify_archive(archive)
    data_root = ensure_extracted(archive)
    records = discover_records(data_root)
    if len(records) != 10_000:
        raise ValueError(f"Expected 10,000 avatars, found {len(records)}")

    heldout = choose_heldout_combinations(records, MIN_OOD_EXAMPLES)
    assignments = assign_splits(records, heldout, SEED)
    output.mkdir(parents=True, exist_ok=True)

    manifest = {
        "version": 1,
        "data_root": os.path.relpath(data_root, output),
        "source_archive_sha256": ARCHIVE_SHA256,
        "seed": SEED,
        "preprocessing": {
            "image_size": IMAGE_SIZE,
            "color_mode": "RGB",
            "transparent_background": "white",
            "resize": "Pillow LANCZOS",
            "normalization": "float32 CHW; pixel / 127.5 - 1; no fitted statistics",
        },
        "split": {
            "in_distribution_fractions": {"train": 0.8, "validation": 0.1, "test": 0.1},
            "heldout_attributes": ["face_color", "face_shape"],
            "heldout_pairs": [list(pair) for pair in heldout],
            "minimum_examples_per_pair": MIN_OOD_EXAMPLES,
        },
        "records": [
            {"id": record.id, "image": record.image, "split": assignments[record.id],
             "attributes": record.attributes}
            for record in records
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    pair_counts = Counter(
        (record.attributes["face_color"], record.attributes["face_shape"])
        for record in records
    )
    train_values = {
        name: sorted({record.attributes[name] for record in records if assignments[record.id] == "train"})
        for name in ATTRIBUTE_VARIANTS
    }
    stats = {
        "total": len(records),
        "split_counts": dict(sorted(Counter(assignments.values()).items())),
        "heldout_pairs": [
            {"face_color": color, "face_shape": shape, "examples": pair_counts[color, shape]}
            for color, shape in heldout
        ],
        "individual_values_in_training": train_values,
    }
    (output / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    preview_names = [record.image for record in records if assignments[record.id] == "train"][:8]
    save_preview(data_root, preview_names, output / "preview.png")
    for image_name in preview_names:
        pixels = load_normalized_image(data_root / image_name, IMAGE_SIZE)
        if pixels.shape != (3, IMAGE_SIZE, IMAGE_SIZE) or not np.isfinite(pixels).all():
            raise ValueError(f"Invalid preprocessed pixels in {image_name}")
        if pixels.min() < -1 or pixels.max() > 1:
            raise ValueError(f"Pixels outside [-1, 1] in {image_name}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/cartoonset10k.tgz"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    stats = prepare(args.archive, args.output)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
