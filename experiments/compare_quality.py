"""Pair validation prompts when bootstrapping a full-panel KID difference."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def compare_features(real, control, candidate):
    """Resample prompt triples, using torch-fidelity's polynomial kernel and MMD."""
    from torch_fidelity.metric_kid import kernel_poly, mmd2

    if real.ndim != 2 or real.shape != control.shape or real.shape != candidate.shape or len(real) < 2:
        raise ValueError("Expected matching real/control/candidate feature panels with at least two prompts")
    real, control, candidate = (value.double().numpy() for value in (real, control, candidate))
    rr = kernel_poly(real, real)
    rc, cc = kernel_poly(real, control), kernel_poly(control, control)
    rn, nn = kernel_poly(real, candidate), kernel_poly(candidate, candidate)
    a, b = mmd2(rr, rc, cc), mmd2(rr, rn, nn)
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(1000):
        indices = rng.integers(0, len(real), size=len(real))
        selected = np.ix_(indices, indices)
        sampled_real = rr[selected]
        differences.append(mmd2(sampled_real, rn[selected], nn[selected])
                           - mmd2(sampled_real, rc[selected], cc[selected]))
    return {"full_panel_kid_control": float(a), "full_panel_kid_candidate": float(b),
            "difference": float(b - a), "paired_95_interval": np.quantile(differences, [.025, .975]).tolist(),
            "bootstrap_unit": "validation prompt with real/control/candidate triple; 1000 draws, seed 42",
            "prompts": len(real), "kernel_precision": "float64",
            "limitation": "Empirical prompt-panel uncertainty, not uncertainty across independent training runs"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a, b = (json.loads(path.read_text()) for path in (args.control, args.candidate))
    for key in ("manifest_sha256", "evaluator_sha256", "prompt_ids", "prompts", "generation_seeds", "split",
                "count_real", "count_generated", "inception_weights_sha256", "feature_layer", "preprocessing",
                "kernel", "torch_fidelity_version", "kid_subsets", "kid_subset_size", "kid_seed"):
        if key not in a or key not in b or a[key] != b[key]:
            raise ValueError(f"Quality protocols differ: {key}")
    if a["split"] != "validation":
        raise ValueError("Quality comparisons for selection require validation")
    left, right = (torch.load(path.parent / "features.pt", map_location="cpu", weights_only=True)
                   for path in (args.control, args.candidate))
    if not torch.equal(left["real"], right["real"]):
        raise ValueError("Real feature panels must be identical")
    result = compare_features(left["real"], left["generated"], right["generated"])
    result.update(control_checkpoint_sha256=a["checkpoint_sha256"],
                  candidate_checkpoint_sha256=b["checkpoint_sha256"],
                  comparator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
