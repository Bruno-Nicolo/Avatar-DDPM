"""Freeze a train-only sample balanced across observed face color/shape pairs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from avatar_diffusion.data import read_attributes


def select(groups, count, seed):
    """Allocate one example per pair per round; break ties by marginal balance."""
    groups = {pair: sorted(names) for pair, names in sorted(groups.items())}
    if count < len(groups) or count > sum(map(len, groups.values())):
        raise ValueError("Count must cover every observed pair and fit the train population")
    rng = random.Random(seed)
    for names in groups.values():
        rng.shuffle(names)
    pairs, colors, shapes = Counter(), Counter(), Counter()
    selected = []
    for _ in range(count):
        available = [pair for pair in groups if pairs[pair] < len(groups[pair])]
        minimum = min(pairs[pair] for pair in available)
        available = [pair for pair in available if pairs[pair] == minimum]
        scores = {pair: 11 * (2 * colors[pair[0]] + 1) + 7 * (2 * shapes[pair[1]] + 1)
                  for pair in available}
        best = min(scores.values())
        pair = rng.choice([pair for pair in available if scores[pair] == best])
        selected.append(groups[pair][pairs[pair]])
        pairs[pair] += 1
        colors[pair[0]] += 1
        shapes[pair[1]] += 1
    return sorted(selected)


def build(manifest_path, data_root, count, seed):
    """Read CSV attributes of train records only, without opening held-out files."""
    manifest = json.loads(manifest_path.read_text())
    groups = defaultdict(list)
    labels = {}
    for record in manifest["records"]:
        if record["split"] == "train":
            name = record["image"]
            attributes = read_attributes((data_root / name).with_suffix(".csv"))
            pair = attributes["face_color"], attributes["face_shape"]
            groups[pair].append(name)
            labels[name] = pair
    images = select(groups, count, seed)
    pairs = Counter(labels[name] for name in images)
    return {"images": images, "count": count, "seed": seed,
            "policy": "round-robin observed train color/shape pairs; minimize 11*sum(color_count^2)+7*sum(shape_count^2); seeded ties and within-pair shuffle",
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "selector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "population": len(labels), "observed_train_pairs": len(groups),
            "selected_pairs": len(pairs),
            "pair_counts": {f"{color},{shape}": value for (color, shape), value in sorted(pairs.items())},
            "color_counts": dict(sorted(Counter(labels[name][0] for name in images).items())),
            "shape_counts": dict(sorted(Counter(labels[name][1] for name in images).items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Selection is frozen; use a new output file")
    result = build(args.manifest, args.data_root, args.count, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "images"}, indent=2))


if __name__ == "__main__":
    main()
