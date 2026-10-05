"""Evaluate the bounded continuation against its saved 8,000-update state."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from avatar_diffusion.evaluate_conditional import evaluate


def accepted_counts(metrics):
    """Count accepted requested targets over exactly four prompts and seeds 0–15."""
    rows = metrics["samples"]
    expected = {(prompt, seed) for prompt in range(4) for seed in range(16)}
    if (len(metrics["training_images"]) != 4 or metrics["seeds"] != list(range(16))
            or len(rows) != 64 or {(row["prompt_index"], row["seed"]) for row in rows} != expected):
        raise ValueError("Expected every fixed prompt/seed pair exactly once")
    return [sum(row["matched"] and row["nearest_target"] == prompt
                for row in rows if row["prompt_index"] == prompt) for prompt in range(4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = Path(__file__).resolve().parent
    protocol = json.loads((artifact / "protocol.json").read_text())
    initial_dir = artifact.parent / "conditional-64x64-width64-step8000"
    for file, key in (("checkpoint.pt", "initial_checkpoint_sha256"),
                      ("overfit-metrics.json", "initial_metrics_sha256")):
        if hashlib.sha256((initial_dir / file).read_bytes()).hexdigest() != protocol[key]:
            raise ValueError("The declared initial state changed")
    saved = torch.load(artifact / "checkpoint.pt", map_location="cpu", weights_only=True)
    initial = torch.load(initial_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    start, final = protocol["start_step"], protocol["final_step"]
    if initial["step"] != start or saved["step"] != final or saved["config"] != initial["config"]:
        raise ValueError("Use the declared final step with unchanged configuration")
    if (saved["training_images"] != initial["training_images"]
            or saved["validation_images"] != initial["validation_images"]
            or saved["loss_history"][:start] != initial["loss_history"]
            or saved["batch_sizes"][:start] != initial["batch_sizes"]):
        raise ValueError("Continuation must preserve source IDs and the initial training history")
    torch.set_num_threads(saved["config"]["environment"]["threads"])
    generator = torch.Generator().set_state(initial["rng"]["training_generator"])
    size = saved["config"]["image_size"]
    for count in saved["batch_sizes"][start:]:
        torch.randint(saved["config"]["timesteps"], (count,), generator=generator)
        torch.randn((count, 3, size, size), generator=generator)
    if not torch.equal(generator.get_state(), saved["rng"]["training_generator"]):
        raise ValueError("Continuation training noise consumption differs from the declared protocol")
    metrics = evaluate(artifact / "checkpoint.pt", Path("data/raw/cartoonset10k"), args.output, count=16)
    reference = json.loads((initial_dir / "overfit-metrics.json").read_text())
    if metrics["prompts"] != reference["prompts"]:
        raise ValueError("Continuation changed the fixed captions")
    counts = accepted_counts(metrics)
    gate = {"checkpoint_sha256": metrics["checkpoint_sha256"],
            "accepted_per_prompt": counts, "accepted_total": sum(counts),
            "required_total": protocol["required_accepted_total"],
            "required_per_prompt": protocol["required_accepted_per_prompt"],
            "passed": sum(counts) >= protocol["required_accepted_total"]
                      and min(counts) >= protocol["required_accepted_per_prompt"],
            "initial_accepted_per_prompt": accepted_counts(reference),
            "configuration_unchanged": True, "initial_history_preserved": True,
            "training_noise_consumption_verified": True}
    (args.output / "gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
