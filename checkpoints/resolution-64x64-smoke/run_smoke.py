"""Reproduce the train/validation-only 64×64 pipeline check from the repo root."""

import argparse
import json
from pathlib import Path

from avatar_diffusion.attribute_probe import train_probe
from avatar_diffusion.evaluate_conditioning import evaluate
from avatar_diffusion.evaluate_probe import evaluate as audit
from avatar_diffusion.prepare_data import prepare
from avatar_diffusion.train import build_parser, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="A new experiment directory")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output directory")
    raw = Path("data/raw/cartoonset10k")
    prepared = args.output / "prepared"
    prepare(raw, prepared, image_size=64)
    full = json.loads((prepared / "manifest.json").read_text())
    subset = dict(full)
    subset["records"] = [row for split, count in (("train", 128), ("validation", 16))
                         for row in sorted((row for row in full["records"] if row["split"] == split),
                                           key=lambda row: row["image"])[:count]]
    manifest = prepared / "probe-smoke-manifest.json"
    manifest.write_text(json.dumps(subset, indent=2) + "\n")
    common = ["--manifest", str(manifest), "--vocab", str(prepared / "vocab.json"),
              "--steps", "20", "--batch-size", "4", "--base-channels", "8", "--timesteps", "25",
              "--samples", "2", "--device", "cpu", "--threads", "4", "--log-every", "20",
              "--checkpoint-every", "20", "--eval-every", "20"]
    for kind in ("unconditional", "conditional"):
        arguments = common + ["--output", str(args.output / f"smoke-{kind}")]
        if kind == "conditional":
            arguments += ["--conditional"]
        train(build_parser().parse_args(arguments))
    probe = args.output / "smoke-probe"
    train_probe(manifest, raw, probe, epochs=1)
    audit(probe / "probe.pt", manifest, raw, probe / "audit.json")
    evaluate(args.output / "smoke-conditional/checkpoint.pt", probe / "probe.pt",
             manifest, raw, args.output / "smoke-conditioning", ordinary=2, validation_only=True)


if __name__ == "__main__":
    main()
