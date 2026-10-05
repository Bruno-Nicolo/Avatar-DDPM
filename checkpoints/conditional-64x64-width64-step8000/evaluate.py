"""Evaluate the width intervention against its fixed 64×64 control and gate."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from avatar_diffusion.evaluate_conditional import evaluate


def accepted_counts(metrics):
    """Count accepted requested targets for every declared prompt/seed pair."""
    if len(metrics["training_images"]) != 4 or metrics["seeds"] != list(range(16)):
        raise ValueError("Expected four targets and seeds 0–15")
    rows = metrics["samples"]
    expected = {(prompt, seed) for prompt in range(4) for seed in range(16)}
    if len(rows) != 64 or {(row["prompt_index"], row["seed"]) for row in rows} != expected:
        raise ValueError("Missing or duplicate prompt/seed pairs")
    return [sum(row["matched"] and row["nearest_target"] == prompt
                for row in rows if row["prompt_index"] == prompt) for prompt in range(4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = Path(__file__).resolve().parent
    protocol = json.loads((artifact / "protocol.json").read_text())
    control_dir = artifact.parent / "conditional-64x64-step8000"
    for file, key in (("checkpoint.pt", "control_checkpoint_sha256"),
                      ("overfit-metrics.json", "control_metrics_sha256")):
        if hashlib.sha256((control_dir / file).read_bytes()).hexdigest() != protocol[key]:
            raise ValueError("The fixed control changed")
    saved = torch.load(artifact / "checkpoint.pt", map_location="cpu", weights_only=True)
    control = torch.load(control_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    if saved["step"] != protocol["final_step"] or saved["config"]["base_channels"] != protocol["base_channels"]:
        raise ValueError("Use the declared final width-64 checkpoint")
    differences = [key for key in control["config"] if saved["config"][key] != control["config"][key]]
    if saved["config"].keys() != control["config"].keys() or differences != ["base_channels"]:
        raise ValueError("The experiment must change only base channels")
    if saved["training_images"] != control["training_images"] or saved["validation_images"] != control["validation_images"]:
        raise ValueError("The experiment must preserve selected source IDs")
    if (saved["examples_seen"] != control["examples_seen"] or saved["sampler"] != control["sampler"]
            or saved["batch_sizes"] != control["batch_sizes"]
            or not torch.equal(saved["rng"]["training_generator"], control["rng"]["training_generator"])):
        raise ValueError("The experiment must preserve batch ordering and training noise consumption")
    metrics = evaluate(artifact / "checkpoint.pt", Path("data/raw/cartoonset10k"), args.output, count=16)
    reference = json.loads((control_dir / "overfit-metrics.json").read_text())
    if metrics["prompts"] != reference["prompts"]:
        raise ValueError("Control and intervention captions differ")
    counts = accepted_counts(metrics)
    gate = {"checkpoint_sha256": metrics["checkpoint_sha256"],
            "accepted_per_prompt": counts, "accepted_total": sum(counts),
            "required_total": protocol["required_accepted_total"],
            "required_per_prompt": protocol["required_accepted_per_prompt"],
            "passed": sum(counts) >= protocol["required_accepted_total"]
                      and min(counts) >= protocol["required_accepted_per_prompt"],
            "control_accepted_per_prompt": accepted_counts(reference),
            "training_noise_rng_matches_control": True,
            "configuration_differences": differences}
    (args.output / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
