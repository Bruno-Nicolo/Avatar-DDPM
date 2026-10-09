"""Train a 10% null-text CFG pilot and evaluate fixed guidance strengths.

Usage: train [standard trainer arguments], evaluate SCALE [conditioning arguments],
or quality SCALE [quality arguments]. Architecture and vocabulary stay unchanged.
"""

import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from avatar_diffusion import evaluate_conditioning, evaluate_quality, train_unconditional
from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.sample_conditional import load_model
from avatar_diffusion.training_metrics import prepare_batch


def null_tokens(vocabulary, count=1):
    """Represent absent text by valid BOS/EOS tokens, padded to checkpoint capacity."""
    ids = torch.zeros(count, vocabulary.max_length, dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    ids[:, :2] = torch.tensor([vocabulary.token_to_id["<bos>"], vocabulary.token_to_id["<eos>"]])
    valid[:, :2] = True
    return ids, valid


def drop_text_batch(batch, vocabulary, seed, step):
    """Drop complete captions with probability 0.1 using a reproducible step-local RNG."""
    images, ids, valid = batch
    generator = torch.Generator().manual_seed(seed + 200_000 + step)
    dropped = torch.rand(len(ids), generator=generator) < .1
    null_ids, null_valid = null_tokens(vocabulary, len(ids))
    return images, torch.where(dropped[:, None], null_ids, ids), torch.where(dropped[:, None], null_valid, valid)


class GuidedDDPM(DDPM):
    """Combine conditional/null epsilon predictions before the unchanged reverse step."""

    def __init__(self, denoiser, timesteps, guidance):
        if not math.isfinite(guidance) or guidance < 1:
            raise ValueError("Guidance must be finite and at least 1")
        super().__init__(denoiser, timesteps)
        self.guidance = guidance
        self.null_context = None

    def predict(self, image, timesteps, context=None):
        conditional = super().predict(image, timesteps, context)
        if self.guidance == 1:
            return conditional
        if self.null_context is None:
            raise ValueError("Guidance requires a trained, encoded null context")
        tokens, valid = self.null_context
        null = super().predict(image, timesteps,
                               (tokens.expand(len(image), -1, -1), valid.expand(len(image), -1)))
        return null + self.guidance * (conditional - null)


def source_hash():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def training_protocol(checkpoint):
    """Reject weights without provenance for this exact null-text training experiment."""
    protocol = json.loads((checkpoint.parent / "experiment.json").read_text())
    if (protocol["action"] != "train" or protocol["source_sha256"] != source_hash()
            or protocol["null_probability"] != .1 or protocol["null_text"] != "BOS EOS"):
        raise ValueError("Sampling/resume requires the same CFG training experiment")
    return protocol


def load_guided(checkpoint, guidance):
    """Load CFG-trained weights and cache null text once for the reverse chain."""
    training_protocol(checkpoint)
    base, vocabulary, saved = load_model(checkpoint)
    model = GuidedDDPM(base.denoiser, len(base.betas), guidance).eval()
    model.load_state_dict(base.state_dict())
    with torch.no_grad():
        model.null_context = model.denoiser.encode_text(*null_tokens(vocabulary))
    return model, vocabulary, saved


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "evaluate", "quality"):
        raise SystemExit("Usage: cfg_ablation train [args] | {evaluate,quality} SCALE [args]")
    action = sys.argv[1]
    guidance = None if action == "train" else float(sys.argv[2])
    arguments = sys.argv[2:] if action == "train" else sys.argv[3:]
    output = Path(arguments[arguments.index("--output") + 1])
    if output.exists():
        raise ValueError("Use a new experiment output directory")
    protocol = {"action": action, "source_sha256": source_hash(), "arguments": arguments,
                "null_probability": .1, "null_text": "BOS EOS", "guidance": guidance}
    if action == "train":
        args = train_unconditional.build_parser().parse_args(arguments)
        if not args.conditional:
            raise ValueError("CFG requires conditional training")
        step = 0
        if args.resume:
            training_protocol(args.resume)
            step = torch.load(args.resume, map_location="cpu", weights_only=True)["step"]
        vocabulary = Vocabulary.load(args.vocab)

        def prepare_cfg(model, batch, device):
            nonlocal step
            batch = drop_text_batch(batch, vocabulary, args.seed, step)
            step += 1
            return prepare_batch(model, batch, device)

        protocol["augmentation_seed"] = "training seed + 200000 + completed updates"
        protocol["validation"] = "full captions, unguided"
        output.mkdir(parents=True)
        (output / "experiment.json").write_text(json.dumps(protocol, indent=2) + "\n")
        with patch.object(train_unconditional, "prepare_batch", prepare_cfg):
            train_unconditional.train(args)
    else:
        if guidance not in (1., 2., 3.):
            raise ValueError("The frozen evaluation uses guidance 1, 2 or 3")
        checkpoint = Path(arguments[arguments.index("--checkpoint") + 1])
        protocol["training_protocol"] = training_protocol(checkpoint)
        evaluator = evaluate_conditioning if action == "evaluate" else evaluate_quality
        if action == "evaluate":
            output.mkdir(parents=True)
        with patch.object(evaluator, "load_model", lambda path: load_guided(path, guidance)), patch.object(
                sys, "argv", [sys.argv[0], *arguments]):
            evaluator.main()
        metrics_path = output / "metrics.json"
        metrics = json.loads(metrics_path.read_text())
        metrics["cfg_sampling"] = {"guidance": guidance, "null_text": "BOS EOS",
                                   "source_sha256": source_hash(),
                                   "denoiser_calls_per_step": 1 if guidance == 1 else 2}
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
        (output / "experiment.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    main()
