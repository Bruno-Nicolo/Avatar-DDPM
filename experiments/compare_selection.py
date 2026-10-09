"""Evaluate a changed train selection with the control's fixed edit targets."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from avatar_diffusion import evaluate_conditioning
from avatar_diffusion.data import read_attributes
from experiments.compare_ablation import compare


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def validate_configs(control, candidate):
    """Permit only selected training contents and count to change."""
    allowed = {"train_count", "train_source_sha256"}
    if control.keys() != candidate.keys() or any(control[key] != candidate[key] for key in control if key not in allowed):
        raise ValueError("Selection comparison permits only train count and source changes")
    if not 0 < control["train_count"] < candidate["train_count"]:
        raise ValueError("Selection comparison requires a larger training subset")


def compare_reports(control, candidate, control_config, candidate_config):
    """Validate original report/config provenance before matching common protocol fields."""
    validate_configs(control_config, candidate_config)
    for report, config in ((control, control_config), (candidate, candidate_config)):
        if report["training_config_sha256"] != config_hash(config):
            raise ValueError("Report does not match supplied training config")
    reference = candidate["edit_reference"]
    if reference["checkpoint_sha256"] != control["checkpoint_sha256"]:
        raise ValueError("Candidate edits must use the control checkpoint reference")
    if reference["wrapper_sha256"] != digest(Path(__file__)):
        raise ValueError("Evaluation and comparison wrapper source differ")
    left = {(row["image"], row["seed"]): row for row in control["rows"]}
    for row in candidate["rows"]:
        if row["captions"] != left[(row["image"], row["seed"])]["captions"]:
            raise ValueError("Paired captions differ")
    paired = deepcopy(candidate)
    paired["training_config_sha256"] = control["training_config_sha256"]
    result = compare(control, paired)
    result["training_selection"] = {
        "control_config_sha256": control["training_config_sha256"],
        "candidate_config_sha256": candidate["training_config_sha256"],
        "control_count": control_config["train_count"], "candidate_count": candidate_config["train_count"],
        "allowed_config_differences": ["train_count", "train_source_sha256"],
        "edit_reference": reference,
        "limitation": "Sample count and stratification change together; single training seed"}
    result["control_checkpoint_sha256"] = control["checkpoint_sha256"]
    result["candidate_checkpoint_sha256"] = candidate["checkpoint_sha256"]
    return result


def evaluate(args):
    control = torch.load(args.control, map_location="cpu", weights_only=True)
    candidate = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    validate_configs(control["config"], candidate["config"])
    def pairs(saved):
        attributes = [read_attributes((args.data_root / name).with_suffix('.csv'))
                      for name in saved["training_images"]]
        return {(row['face_color'], row['face_shape']) for row in attributes}
    reference_pairs = pairs(control)
    if not reference_pairs <= pairs(candidate):
        raise ValueError("Candidate training must cover all control edit pairs")
    original = evaluate_conditioning.alternate
    def fixed_alternate(current, count, other, train_pairs, field):
        return original(current, count, other, reference_pairs, field)
    with patch.object(evaluate_conditioning, "alternate", fixed_alternate):
        result = evaluate_conditioning.evaluate(args.checkpoint, args.probe, args.manifest, args.data_root,
                                               args.output, ordinary=16, split="validation")
    result["edit_reference"] = {"checkpoint_sha256": digest(args.control),
                                "pairs": [list(pair) for pair in sorted(reference_pairs)],
                                "wrapper_sha256": digest(Path(__file__))}
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("--control", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--probe", type=Path, required=True)
    run.add_argument("--manifest", type=Path, default=Path('data/prepared/manifest.json'))
    run.add_argument("--data-root", type=Path, default=Path('data/raw/cartoonset10k'))
    run.add_argument("--output", type=Path, required=True)
    comparison = sub.add_parser("compare")
    for name in ('control', 'candidate', 'control-config', 'candidate-config', 'output'):
        comparison.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'evaluate':
        evaluate(args)
    else:
        result = compare_reports(json.loads(args.control.read_text()), json.loads(args.candidate.read_text()),
                                 json.loads(args.control_config.read_text())['config'],
                                 json.loads(args.candidate_config.read_text())['config'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
