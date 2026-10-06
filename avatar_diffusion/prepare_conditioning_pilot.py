"""Build a balanced training subset while preserving untouched test and OOD splits."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.data import read_attributes
from avatar_diffusion.captions import CAPTION_STYLES, Vocabulary, caption_from_attributes


def prepare(source_manifest: Path, data_root: Path, output: Path,
            train_count: int = 1024, validation_count: int = 128, seed: int = 42,
            face_pair_vocab: Path | None = None,
            face_pair_hair_vocab: Path | None = None,
            hair_balance: bool = False, validation_manifest: Path | None = None):
    manifest_bytes = source_manifest.read_bytes()
    source = json.loads(manifest_bytes)
    training = defaultdict(list)
    validation = []
    hair_by_image = {}
    hair_counts = Counter()
    for row in source["records"]:
        if row["split"] == "train":
            attrs = read_attributes((data_root / row["image"]).with_suffix(".csv"))
            training[attrs["face_color"], attrs["face_shape"]].append(row["image"])
            if hair_balance:
                hair = ATTRIBUTE_LABELS["hair"][attrs["hair"]]
                hair_by_image[row["image"]] = hair
                hair_counts[hair] += 1
        elif row["split"] == "validation":
            validation.append(row["image"])
    if train_count < len(training) or train_count > sum(map(len, training.values())):
        raise ValueError("Training count must cover every seen color-shape pair")
    if not 1 <= validation_count <= len(validation):
        raise ValueError("Invalid validation count")
    rng = random.Random(seed)
    pairs = sorted(training)
    rng.shuffle(pairs)
    quota, remainder = divmod(train_count, len(pairs))
    chosen_train = set()
    for index, pair in enumerate(pairs):
        count = quota + (index < remainder)
        if len(training[pair]) < count:
            raise ValueError(f"Insufficient examples for pair {pair}")
        if hair_balance:
            ranked = sorted((-math.log(max(rng.random(), 1e-12)) * hair_counts[hair_by_image[name]], name)
                            for name in sorted(training[pair]))
            chosen_train.update(name for _, name in ranked[:count])
        else:
            chosen_train.update(rng.sample(sorted(training[pair]), count))
    if validation_manifest is None:
        chosen_validation = set(rng.sample(sorted(validation), validation_count))
    else:
        reference = json.loads(validation_manifest.read_text())
        chosen_validation = {row["image"] for row in reference["records"]
                             if row["split"] == "validation"}
        if len(chosen_validation) != validation_count or not chosen_validation <= set(validation):
            raise ValueError("Validation manifest must select the requested source validation images")
    pilot = copy.deepcopy(source)
    pilot["records"] = [row for row in source["records"]
                        if row["split"] not in ("train", "validation")
                        or row["image"] in chosen_train | chosen_validation]
    pilot["pilot_subset"] = {"source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                             "seed": seed, "training_count": train_count,
                             "validation_count": validation_count,
                             "selection": ("equal_color_shape_quota_inverse_hair_frequency"
                                           if hair_balance else "equal_quota_per_seen_face_color_face_shape_pair")}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(pilot, indent=2) + "\n")
    for path, style in ((face_pair_vocab, "face-pair"),
                        (face_pair_hair_vocab, "face-pair-hair")):
        if path is None:
            continue
        vocabulary = Vocabulary.from_training_captions(
            (caption_from_attributes(read_attributes((data_root / name).with_suffix(".csv")),
                                    CAPTION_STYLES[style])
             for name in sorted(chosen_train)), fields=CAPTION_STYLES[style])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"tokens": vocabulary.tokens,
                                    "max_length": vocabulary.max_length}, indent=2) + "\n")
    return {"training_images": len(chosen_train), "validation_images": len(chosen_validation),
            "seen_training_pairs": len(pairs), "test_images": sum(row["split"] == "test" for row in pilot["records"]),
            "compositional_ood_images": sum(row["split"] == "compositional_ood" for row in pilot["records"]),
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared/conditioning-pilot-manifest.json"))
    parser.add_argument("--face-pair-vocab", type=Path, default=Path("data/prepared/conditioning-pilot-face-pair-vocab.json"))
    parser.add_argument("--face-pair-hair-vocab", type=Path,
                        default=Path("data/prepared/conditioning-pilot-face-pair-hair-vocab.json"))
    parser.add_argument("--train-count", type=int, default=1024)
    parser.add_argument("--validation-count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--hair-balance", action="store_true",
                        help="Sample each color-shape quota with inverse-frequency hair-group weights")
    parser.add_argument("--validation-manifest", type=Path,
                        help="Reuse an existing validation subset for matched pilot comparisons")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_manifest, args.data_root, args.output,
                             args.train_count, args.validation_count, args.seed,
                             args.face_pair_vocab, args.face_pair_hair_vocab,
                             args.hair_balance, args.validation_manifest), indent=2))


if __name__ == "__main__":
    main()
