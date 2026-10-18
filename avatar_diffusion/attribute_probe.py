"""Train a small independent face-color and face-shape judge on real avatars."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.reproducibility import configure, environment


class AttributeProbe(nn.Module):
    """Predict the two held-out attributes from 32×32 pixels, without pretrained weights."""

    def __init__(self, activation=nn.GELU):
        super().__init__()
        layers = []
        channels = 3
        for width in (32, 64, 128):
            layers.extend((nn.Conv2d(channels, width, 3, padding=1), nn.BatchNorm2d(width),
                           activation(), nn.AvgPool2d(2)))
            channels = width
        self.features = nn.Sequential(*layers)
        self.hidden = nn.Sequential(nn.Flatten(), nn.Linear(128 * 4 * 4, 128), activation())
        self.color = nn.Linear(128, 11)
        self.shape = nn.Linear(128, 7)

    def forward(self, images):
        hidden = self.hidden(self.features(images))
        return self.color(hidden), self.shape(hidden)


def load_probe(path: Path, *, reference: bool = False):
    """Load a judge with an explicitly matched activation architecture."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if reference:
        from avatar_diffusion.reference_model import ReferenceAttributeProbe
        if "activation" in saved:
            raise ValueError("Expected an original SiLU reference judge")
        model = ReferenceAttributeProbe()
    else:
        if saved.get("activation") != "gelu":
            raise ValueError("Expected a retrained GELU judge; use --reference for historical evaluations")
        model = AttributeProbe()
    model.load_state_dict(saved["model"])
    return model.eval()


def split_names(manifest: dict, split: str) -> list[str]:
    if split not in ("train", "validation", "test", "compositional_ood"):
        raise ValueError(f"Unknown split: {split}")
    return sorted(row["image"] for row in manifest["records"] if row["split"] == split)


def load_split(manifest: dict, data_root: Path, split: str):
    """Load a named split and its source metadata without fitting any representation."""
    names = split_names(manifest, split)
    images = torch.stack([torch.from_numpy(load_normalized_image(data_root / name)) for name in names])
    labels = []
    for name in names:
        attributes = read_attributes((data_root / name).with_suffix(".csv"))
        labels.append((attributes["face_color"], attributes["face_shape"]))
    labels = torch.tensor(labels, dtype=torch.long)
    return images, labels


@torch.no_grad()
def accuracy(model: AttributeProbe, images: torch.Tensor, labels: torch.Tensor, batch_size: int = 256):
    model.eval()
    correct = [0, 0]
    for start in range(0, len(images), batch_size):
        predictions = model(images[start:start + batch_size])
        actual = labels[start:start + batch_size]
        for index in range(2):
            correct[index] += (predictions[index].argmax(1) == actual[:, index]).sum().item()
    return {"count": len(images), "face_color_accuracy": correct[0] / len(images),
            "face_shape_accuracy": correct[1] / len(images)}


def train_probe(manifest_path: Path, data_root: Path, output: Path, epochs: int = 10):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    configure(42, 4)
    manifest = json.loads(manifest_path.read_text())
    train_images, train_labels = load_split(manifest, data_root, "train")
    val_images, val_labels = load_split(manifest, data_root, "validation")
    model = AttributeProbe()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    best_score = -1.0
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_images), generator=torch.Generator().manual_seed(42 + epoch))
        total_loss = 0.0
        for indices in order.split(128):
            images, labels = train_images[indices], train_labels[indices]
            color, shape = model(images)
            loss = F.cross_entropy(color, labels[:, 0]) + F.cross_entropy(shape, labels[:, 1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        row = {"epoch": epoch + 1, "train_loss": total_loss / len(train_images),
               "validation": accuracy(model, val_images, val_labels)}
        history.append(row)
        print(json.dumps(row), flush=True)
        score = (row["validation"]["face_color_accuracy"]
                 + row["validation"]["face_shape_accuracy"])
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "selected_epoch": epoch + 1,
                        "validation": row["validation"], "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                        "train_count": len(train_images), "activation": "gelu", "environment": environment()}, output / "probe.pt")
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    selected = torch.load(output / "probe.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(selected["model"])
    summary = {"selected_epoch": selected["selected_epoch"], "training": accuracy(model, train_images, train_labels),
               "validation": selected["validation"], "parameters": sum(p.numel() for p in model.parameters())}
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/attribute-probe"))
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(train_probe(args.manifest, args.data_root, args.output, args.epochs), indent=2))


if __name__ == "__main__":
    main()
