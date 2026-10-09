"""Report paired prompt-level uncertainty before accepting a caption intervention."""

import argparse
import json
from pathlib import Path

import numpy as np


FIELDS = ("color_edit_success", "shape_edit_success", "color_edit_preserves_shape",
          "shape_edit_preserves_color", "color_edit_rmse", "shape_edit_rmse", "seed_change_rmse",
          "original_color_correct", "original_shape_correct")


def compare(control, candidate, parameter_budget=1.0):
    """Bootstrap whole prompts, keeping all paired seeds together in each draw."""
    if not np.isfinite(parameter_budget) or parameter_budget < 1:
        raise ValueError("Parameter budget must be finite and at least 1")
    for key in ("manifest_sha256", "attribute_probe_sha256", "generation_seeds", "split",
                "evaluator_sha256", "training_config_sha256", "training_steps", "training_examples_seen"):
        if control[key] != candidate[key]:
            raise ValueError(f"Ablation protocols differ: {key}")
    if control["split"] != "validation":
        raise ValueError("Select interventions on validation only")
    left = {(row["image"], row["seed"]): row for row in control["rows"]}
    right = {(row["image"], row["seed"]): row for row in candidate["rows"]}
    if left.keys() != right.keys() or len(left) != len(control["rows"]) or len(right) != len(candidate["rows"]):
        raise ValueError("Prompts and seed pairs must match exactly without duplicates")
    for key in left:
        for field in ("requested", "edited_color", "edited_shape", "next_seed"):
            if left[key][field] != right[key][field]:
                raise ValueError(f"Paired targets differ: {key}, {field}")
    prompts = sorted({name for name, seed in left})
    if len(prompts) < 2:
        raise ValueError("At least two prompts are required")
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(prompts), size=(2000, len(prompts)))
    results = {}
    for field in FIELDS:
        def means(rows):
            return np.array([np.mean([row[field] for (name, seed), row in rows.items() if name == prompt])
                             for prompt in prompts])
        a, b = means(left), means(right)
        differences = b - a
        bounds = np.quantile(differences[draws].mean(axis=1), [.025, .975])
        results[field] = {"control": float(a.mean()), "candidate": float(b.mean()),
                          "difference": float(differences.mean()), "paired_95_interval": bounds.tolist()}
    def improved(field):
        result = results[field]
        return result["difference"] >= .05 and result["paired_95_interval"][0] > 0
    checks = {
        "color_semantic_improvement": improved("color_edit_success"),
        "other_semantic_metric_preserved": all(results[field]["paired_95_interval"][0] >= -.05
                                               for field in FIELDS[:2]),
        "unedited_attributes_preserved": all(results[field]["paired_95_interval"][0] >= -.05
                                              for field in FIELDS[2:4]),
        "original_prompt_accuracy_preserved": all(results[field]["paired_95_interval"][0] >= -.05
                                                  for field in FIELDS[7:]),
        "seed_diversity_retained": results["seed_change_rmse"]["candidate"] >=
                                   .8 * results["seed_change_rmse"]["control"],
        "parameter_budget_respected": candidate["model_parameters"] <= parameter_budget * control["model_parameters"],
    }
    return {"parameter_ratio": candidate["model_parameters"] / control["model_parameters"],
            "parameter_budget": parameter_budget, "prompts": len(prompts), "seeds": control["generation_seeds"],
            "bootstrap_unit": "prompt with all seeds; 2000 paired draws, seed 42",
            "metrics": results, "checks": checks, "pilot_passed": all(checks.values()),
            "promotion": "A passing pilot still requires full-split training and image-quality evaluation."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parameter-budget", type=float, default=1.0)
    args = parser.parse_args()
    result = compare(json.loads(args.control.read_text()), json.loads(args.candidate.read_text()), args.parameter_budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
