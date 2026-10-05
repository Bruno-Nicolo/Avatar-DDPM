"""Evaluate the final four-target checkpoint against the predeclared overfit gate."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from avatar_diffusion.evaluate_conditional import evaluate


def accepted_counts(metrics: dict) -> list[int]:
    """Count accepted requested targets over exactly four prompts and seeds 0–15."""
    if len(metrics["training_images"]) != 4 or metrics["seeds"] != list(range(16)):
        raise ValueError("The fixed protocol requires four prompts and seeds 0–15")
    rows = metrics["samples"]
    expected = {(prompt, seed) for prompt in range(4) for seed in range(16)}
    if len(rows) != 64 or {(row["prompt_index"], row["seed"]) for row in rows} != expected:
        raise ValueError("Missing or duplicate prompt/seed results")
    return [sum(row["matched"] and row["nearest_target"] == prompt
                for row in rows if row["prompt_index"] == prompt) for prompt in range(4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = Path(__file__).resolve().parent
    protocol = json.loads((artifact / "protocol.json").read_text())
    checkpoint = artifact / "checkpoint.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["step"] != protocol["final_step"] or saved["config"]["image_size"] != protocol["resolution"]:
        raise ValueError("Evaluate the declared final checkpoint at 64×64")
    reference_path = artifact.parent / "conditional-32x32-step8000/overfit-metrics.json"
    if hashlib.sha256(reference_path.read_bytes()).hexdigest() != protocol["reference_metrics_sha256"]:
        raise ValueError("The fixed 32×32 reference metrics changed")
    reference = json.loads(reference_path.read_text())
    metrics = evaluate(checkpoint, Path("data/raw/cartoonset10k"), args.output, count=16)
    if metrics["training_images"] != reference["training_images"] or metrics["prompts"] != reference["prompts"]:
        raise ValueError("Resolution diagnostics must use identical source IDs and captions")
    counts = accepted_counts(metrics)
    gate = {"checkpoint_sha256": metrics["checkpoint_sha256"],
            "accepted_per_prompt": counts, "accepted_total": sum(counts),
            "required_total": protocol["required_accepted_total"],
            "required_per_prompt": protocol["required_accepted_per_prompt"],
            "passed": sum(counts) >= protocol["required_accepted_total"]
                      and min(counts) >= protocol["required_accepted_per_prompt"],
            "reference_32x32_accepted_per_prompt": accepted_counts(reference)}
    (args.output / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
