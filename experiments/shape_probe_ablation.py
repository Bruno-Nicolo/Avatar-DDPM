"""Compare shape supervision with and without gamma augmentation on real train images.

Both arms use two forwards per batch: clean color supervision and shape supervision.
Only the candidate's shape branch sees a random gamma in [0.6, 1.6]. Selection
uses clean validation accuracy; the frozen photometric audit is run afterwards.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from avatar_diffusion.reference_model import ReferenceAttributeProbe as AttributeProbe
from avatar_diffusion.attribute_probe import accuracy, load_split
from avatar_diffusion.reproducibility import configure, environment


def gamma_transform(images, gamma):
    """Apply one positive RGB exponent per image without changing spatial coordinates."""
    gamma = torch.as_tensor(gamma, dtype=images.dtype, device=images.device)
    if gamma.ndim == 1:
        if len(gamma) != len(images):
            raise ValueError("Expected one gamma per image")
        gamma = gamma[:, None, None, None]
    if not torch.isfinite(gamma).all() or not (gamma > 0).all():
        raise ValueError("Gamma must be finite and positive")
    return 2 * ((images + 1) / 2).clamp(0, 1).pow(gamma) - 1


def train(manifest_path, data_root, output, augmented, epochs=10):
    if epochs < 1 or output.exists():
        raise ValueError("Use positive epochs and a new output directory")
    configure(42, 4)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    images, labels = load_split(manifest, data_root, "train")
    validation_images, validation_labels = load_split(manifest, data_root, "validation")
    model = AttributeProbe()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    augmentation_rng = torch.Generator().manual_seed(142)
    output.mkdir(parents=True)
    protocol = {"intervention": "shape_gamma" if augmented else "control", "epochs": epochs,
                "seed": 42, "augmentation_seed": 142, "gamma_range": [.6, 1.6],
                "batch_size": 128, "forwards_per_update": 2,
                "selection": "highest sum of clean validation color and shape accuracy",
                "acceptance": {"clean_accuracy_max_drop": .01,
                               "minimum_stress_shape_accuracy_gain": .03,
                               "minimum_stress_prediction_preservation_gain": .05},
                "train_count": len(images), "validation_count": len(validation_images),
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "environment": environment()}
    (output / "experiment.json").write_text(json.dumps(protocol, indent=2) + "\n")
    history, best = [], -1.
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(images), generator=torch.Generator().manual_seed(42 + epoch))
        total = 0.
        for indices in order.split(128):
            batch, target = images[indices], labels[indices]
            gamma = .6 + torch.rand(len(batch), generator=augmentation_rng)
            shape_images = gamma_transform(batch, gamma) if augmented else batch
            color = model(batch)[0]
            shape = model(shape_images)[1]
            loss = F.cross_entropy(color, target[:, 0]) + F.cross_entropy(shape, target[:, 1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        metrics = accuracy(model, validation_images, validation_labels)
        row = {"epoch": epoch + 1, "train_loss": total / len(images), "validation": metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        score = metrics["face_color_accuracy"] + metrics["face_shape_accuracy"]
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "selected_epoch": epoch + 1,
                        "validation": metrics, "manifest_sha256": protocol["manifest_sha256"],
                        "train_count": len(images), "environment": environment(),
                        "experiment": protocol}, output / "probe.pt")
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--augmented", action="store_true")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    train(args.manifest, args.data_root, args.output, args.augmented, args.epochs)


if __name__ == "__main__":
    main()
