"""Audit the frozen shape judge under photometric changes with fixed geometry."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from avatar_diffusion.reference_model import ReferenceAttributeProbe as AttributeProbe
from avatar_diffusion.attribute_probe import load_split


@torch.no_grad()
def audit(probe_path, manifest_path, data_root, output):
    torch.set_num_threads(4)
    manifest_bytes = manifest_path.read_bytes()
    snapshot = torch.load(probe_path, map_location="cpu", weights_only=True)
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if snapshot["manifest_sha256"] != manifest_hash:
        raise ValueError("Probe and audit must use the same manifest")
    images, labels = load_split(json.loads(manifest_bytes), data_root, "validation")
    model = AttributeProbe().eval()
    model.load_state_dict(snapshot["model"])
    original = torch.cat([model(batch)[1].argmax(1) for batch in images.split(128)])
    results = []
    for gamma in (.7, 1., 1.3):
        changed = 2 * ((images + 1) / 2).clamp(0, 1).pow(gamma) - 1
        predicted = torch.cat([model(batch)[1].argmax(1) for batch in changed.split(128)])
        results.append({"gamma": gamma,
                        "shape_accuracy": (predicted == labels[:, 1]).sum().item() / len(images),
                        "shape_prediction_preserved": (predicted == original).sum().item() / len(images)})
    result = {"split": "validation", "count": len(images), "results": results,
              "transform": "Global RGB gamma; spatial coordinates and black/white endpoints unchanged",
              "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
              "manifest_sha256": manifest_hash,
              "audit_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "limitation": "Photometric stress test, not a calibrated simulation of generated images; does not excuse generator regressions"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.probe, args.manifest, args.data_root, args.output)


if __name__ == "__main__":
    main()
