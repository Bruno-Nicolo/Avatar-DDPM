"""Build captions and vocabulary from a prepared split manifest.

Run from the repository root with ``python -m avatar_diffusion.prepare_text``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from avatar_diffusion.captions import Vocabulary, caption_from_attributes


def prepare(manifest_path: Path, output: Path) -> dict:
    """Use only training captions to fit vocabulary and sequence length."""

    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    records = manifest["records"]
    train_captions = [
        caption_from_attributes(record["attributes"])
        for record in records if record["split"] == "train"
    ]
    vocabulary = Vocabulary.from_training_captions(train_captions)

    # Captions for other splits are generated after the training vocabulary is fixed.
    caption_rows = [
        {
            "id": record["id"],
            "split": record["split"],
            "caption": caption_from_attributes(record["attributes"]),
        }
        for record in records
    ]

    # Validation and test captions are checked only after the vocabulary is fixed.
    unknown_id = vocabulary.token_to_id["<unk>"]
    unknown_counts = {}
    for row in caption_rows:
        ids, _ = vocabulary.encode(row["caption"])
        unknown_counts[row["split"]] = unknown_counts.get(row["split"], 0) + int((ids == unknown_id).sum())

    output.mkdir(parents=True, exist_ok=True)
    vocab_data = {
        "version": 1,
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "fitted_on": "train only",
        "training_captions": len(train_captions),
        "max_length": vocabulary.max_length,
        "tokens": list(vocabulary.tokens),
    }
    (output / "vocab.json").write_text(json.dumps(vocab_data, indent=2) + "\n", encoding="utf-8")
    with (output / "captions.jsonl").open("w", encoding="utf-8") as captions_file:
        for row in caption_rows:
            captions_file.write(json.dumps(row) + "\n")
    stats = {
        "caption_count": len(caption_rows),
        "training_caption_count": len(train_captions),
        "vocabulary_size": len(vocabulary.tokens),
        "max_length_with_bos_eos": vocabulary.max_length,
        "unknown_token_counts_by_split": dict(sorted(unknown_counts.items())),
        "example_training_caption": train_captions[0],
    }
    (output / "text_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.output), indent=2))


if __name__ == "__main__":
    main()
