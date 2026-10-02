"""Audit the saved attribute judge on real validation images without retraining."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.attribute_probe import AttributeProbe, load_split
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.reproducibility import configure


def classification_metrics(actual: torch.Tensor, predicted: torch.Tensor, classes: int) -> dict:
    """Return confusion counts (true rows, predicted columns) and per-class recall."""
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Expected matching nonempty label vectors")
    if classes < 1 or ((actual < 0) | (actual >= classes) | (predicted < 0) | (predicted >= classes)).any():
        raise ValueError("Labels must be inside the declared class range")
    matrix = torch.bincount(actual * classes + predicted, minlength=classes ** 2).reshape(classes, classes)
    support = matrix.sum(1)
    recalls = [matrix[index, index].item() / count if count else None
               for index, count in enumerate(support.tolist())]
    observed = [value for value in recalls if value is not None]
    return {
        "count": len(actual), "accuracy": matrix.diag().sum().item() / len(actual),
        "macro_recall_observed_classes": sum(observed) / len(observed),
        "confusion_matrix": matrix.tolist(),
        "per_class": [{"class": index, "support": count, "recall": recalls[index]}
                      for index, count in enumerate(support.tolist())],
    }


@torch.no_grad()
def evaluate(probe_path: Path, manifest_path: Path, data_root: Path, output: Path) -> dict:
    """Record validation predictions and source hashes for a fixed judge checkpoint."""
    configure(42, 4)
    manifest_bytes = manifest_path.read_bytes()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    snapshot = torch.load(probe_path, map_location="cpu", weights_only=True)
    if snapshot["manifest_sha256"] != manifest_hash:
        raise ValueError("Attribute probe and validation manifest differ")
    dataset = AvatarDataset(manifest_path, data_root, "validation")
    images, labels = load_split(json.loads(manifest_bytes), data_root, "validation")
    model = AttributeProbe().eval()
    model.load_state_dict(snapshot["model"])
    predictions = torch.cat([torch.stack([logits.argmax(1) for logits in model(batch)], dim=1)
                             for batch in images.split(256)])
    attributes = ("face_color", "face_shape")
    metrics = {
        field: {"class_labels": list(ATTRIBUTE_LABELS[field]),
                **classification_metrics(labels[:, index], predictions[:, index], len(ATTRIBUTE_LABELS[field]))}
        for index, field in enumerate(attributes)
    }
    result = {
        "split": "validation", "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
        "manifest_sha256": manifest_hash, "validation_source_sha256": dataset.fingerprint(),
        "selected_epoch": snapshot["selected_epoch"],
        "confusion_matrix_axes": "rows=true class, columns=predicted class", "attributes": metrics,
        "rows": [{"image": name,
                  "actual": {field: int(labels[index, column]) for column, field in enumerate(attributes)},
                  "predicted": {field: int(predictions[index, column]) for column, field in enumerate(attributes)}}
                 for index, name in enumerate(dataset.names)],
    }
    # The audit uses labels even when the dataset has no caption encoder.
    digest = hashlib.sha256()
    for name in dataset.names:
        digest.update(name.encode() + b"\0")
        digest.update((data_root / name).with_suffix(".csv").read_bytes())
    result["validation_metadata_sha256"] = digest.hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"split": "validation", "output": str(output),
                      "attributes": {field: {key: values[key] for key in
                                              ("count", "accuracy", "macro_recall_observed_classes")}
                                     for field, values in metrics.items()}}, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path,
                        default=Path("checkpoints/conditional-full-32x32-step5000/attribute-probe.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/attribute-probe-validation/metrics.json"))
    args = parser.parse_args()
    evaluate(args.probe, args.manifest, args.data_root, args.output)


if __name__ == "__main__":
    main()
