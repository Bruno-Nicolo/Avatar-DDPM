"""Dataset metadata, reproducible splits, and image preprocessing."""

from __future__ import annotations

import csv
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = 32
PREPROCESSING = {
    "image_size": IMAGE_SIZE,
    "color_mode": "RGB",
    "transparent_background": "white",
    "resize": "Pillow LANCZOS",
    "normalization": "float32 CHW; pixel / 127.5 - 1",
}
SPLIT_SEED = 42
MIN_OOD_EXAMPLES = 50


def preprocessing_for(image_size: int) -> dict:
    """Describe the supported source-image transform at the chosen resolution."""
    if type(image_size) is not int or image_size not in (32, 64):
        raise ValueError("image_size must be 32 or 64")
    return dict(PREPROCESSING, image_size=image_size)


def validate_preprocessing(config: dict) -> int:
    """Validate every transform field before decoding images; return the resolution."""
    if not isinstance(config, dict):
        raise ValueError("Manifest preprocessing must be a complete transform description")
    try:
        expected = preprocessing_for(config.get("image_size"))
    except ValueError as error:
        raise ValueError("Manifest preprocessing image_size must be 32 or 64") from error
    if config != expected:
        raise ValueError(f"Manifest preprocessing differs from implemented transform: expected {expected}, got {config}")
    return config["image_size"]


# Variant counts are part of the published Cartoon Set 1.0 metadata schema.
ATTRIBUTE_VARIANTS = {
    "chin_length": 3,
    "eye_angle": 3,
    "eye_lashes": 2,
    "eye_lid": 2,
    "eyebrow_shape": 14,
    "eyebrow_weight": 2,
    "eyebrow_thickness": 4,
    "eyebrow_width": 3,
    "eye_color": 5,
    "eye_eyebrow_distance": 3,
    "eye_slant": 3,
    "face_color": 11,
    "face_shape": 7,
    "facial_hair": 15,
    "glasses": 12,
    "glasses_color": 7,
    "hair": 111,
    "hair_color": 10,
}


@dataclass(frozen=True)
class AvatarRecord:
    """One PNG and the 18 integer attributes in its matching CSV."""

    image: str
    attributes: dict[str, int]

    @property
    def id(self) -> str:
        return Path(self.image).stem


def read_attributes(csv_path: Path) -> dict[str, int]:
    """Validate one metadata CSV against the documented Cartoon Set schema."""

    attributes = {}
    with csv_path.open(newline="", encoding="utf-8") as metadata_file:
        for row in csv.reader(metadata_file):
            if len(row) != 3:
                raise ValueError(f"Expected three columns in {csv_path}: {row}")
            name = row[0].strip()
            if name not in ATTRIBUTE_VARIANTS or name in attributes:
                raise ValueError(f"Unknown or duplicate attribute {name!r} in {csv_path}")
            value, variants = (int(item.strip()) for item in row[1:])
            if variants != ATTRIBUTE_VARIANTS[name] or not 0 <= value < variants:
                raise ValueError(f"Invalid value or variant count for {name} in {csv_path}")
            attributes[name] = value
    if attributes.keys() != ATTRIBUTE_VARIANTS.keys():
        missing = ATTRIBUTE_VARIANTS.keys() - attributes.keys()
        raise ValueError(f"Missing attributes in {csv_path}: {sorted(missing)}")
    return attributes


def discover_records(data_root: Path) -> list[AvatarRecord]:
    """Pair each CSV with its PNG without opening every large source image."""

    records = []
    for csv_path in sorted(data_root.glob("*.csv")):
        image_path = csv_path.with_suffix(".png")
        if not image_path.is_file():
            raise FileNotFoundError(f"Missing image for {csv_path}")
        record = AvatarRecord(image_path.name, read_attributes(csv_path))
        records.append(record)
    if not records:
        raise ValueError(f"No metadata CSVs found in {data_root}")
    if len(records) != len(list(data_root.glob("*.png"))):
        raise ValueError("PNG and CSV counts differ")
    return records


def _values_present(records: list[AvatarRecord]) -> dict[str, set[int]]:
    return {name: {record.attributes[name] for record in records} for name in ATTRIBUTE_VARIANTS}


def choose_heldout_combinations(
    records: list[AvatarRecord], min_examples: int = 50
) -> list[tuple[int, int]]:
    """Pick two populated color-shape pairs while retaining every single value."""

    counts = Counter(
        (record.attributes["face_color"], record.attributes["face_shape"])
        for record in records
    )
    candidates = sorted(
        (pair for pair, count in counts.items() if count >= min_examples),
        key=lambda pair: (-counts[pair], pair),
    )
    full_values = _values_present(records)
    for index, first in enumerate(candidates):
        for second in candidates[index + 1 :]:
            if first[0] == second[0] or first[1] == second[1]:
                continue
            heldout = {first, second}
            remaining = [
                record for record in records
                if (record.attributes["face_color"], record.attributes["face_shape"]) not in heldout
            ]
            if _values_present(remaining) == full_values:
                return [first, second]
    raise ValueError("No two populated, distinct held-out pairs preserve all attribute values")


def assign_splits(
    records: list[AvatarRecord], heldout_pairs: list[tuple[int, int]], seed: int
) -> dict[str, str]:
    """Assign IDs to train/validation/ordinary test/compositional OOD."""

    heldout = set(heldout_pairs)
    in_distribution = [
        record for record in records
        if (record.attributes["face_color"], record.attributes["face_shape"]) not in heldout
    ]
    ood = [
        record for record in records
        if (record.attributes["face_color"], record.attributes["face_shape"]) in heldout
    ]
    shuffled = sorted(in_distribution, key=lambda record: record.id)
    random.Random(seed).shuffle(shuffled)
    n_train = int(0.8 * len(shuffled))
    n_validation = int(0.1 * len(shuffled))
    assignments = {}
    for index, record in enumerate(shuffled):
        split = "train" if index < n_train else "validation" if index < n_train + n_validation else "test"
        assignments[record.id] = split
    assignments.update({record.id: "compositional_ood" for record in ood})
    train_records = [record for record in records if assignments[record.id] == "train"]
    if _values_present(train_records) != _values_present(records):
        raise ValueError("Training split does not contain every observed individual attribute value")
    return assignments


def load_split(data_root: Path) -> tuple[list[AvatarRecord], list[tuple[int, int]], dict[str, str]]:
    """Rebuild the saved split definition from the same source dataset."""

    records = discover_records(data_root)
    heldout = choose_heldout_combinations(records, MIN_OOD_EXAMPLES)
    assignments = assign_splits(records, heldout, SPLIT_SEED)
    return records, heldout, assignments


def load_image(image_path: Path, size: int = IMAGE_SIZE) -> Image.Image:
    """Composite transparency on white, resize, and return an RGB image."""

    with Image.open(image_path) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, "white")
        canvas.alpha_composite(rgba)
        return canvas.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def load_normalized_image(image_path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Return float32 channels-first pixels in [-1, 1] for a DDPM."""

    rgb = np.asarray(load_image(image_path, size), dtype=np.float32)
    return np.transpose(rgb / 127.5 - 1.0, (2, 0, 1))
