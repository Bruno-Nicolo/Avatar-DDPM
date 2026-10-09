"""Isolate training on partial attribute captions without changing the generator.

Train from scratch, or resume this same experiment. Standard checkpoint sampling
is unchanged. Evaluation uses either full captions or just face color and shape,
with identical prompts for control and candidate and omitted attributes left free.
"""

import hashlib
import json
from pathlib import Path
import sys

import torch

from avatar_diffusion import evaluate_conditioning, train_unconditional
from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.training_metrics import prepare_batch


PREFIX = "a cartoon avatar with "


def partial_caption(caption, generator):
    """Keep a full caption half the time; otherwise retain 1–17 intact clauses."""
    if not caption.startswith(PREFIX) or not caption.endswith("."):
        raise ValueError("Expected a structured full caption")
    clauses = [part.strip() for part in caption[len(PREFIX):-1].split(",")]
    if len(clauses) != 18 or not all(clauses):
        raise ValueError("Expected exactly 18 attribute clauses")
    if torch.rand((), generator=generator).item() < .5:
        return caption
    count = torch.randint(1, 18, (), generator=generator).item()
    keep = set(torch.randperm(18, generator=generator)[:count].tolist())
    return PREFIX + ", ".join(clause for index, clause in enumerate(clauses) if index in keep) + "."


def face_caption(attributes):
    """Request only the two evaluated attributes; all remaining attributes are free."""
    caption_from_attributes(attributes)
    return PREFIX + ", ".join(ATTRIBUTE_LABELS[field][attributes[field]]
                               for field in ("face_color", "face_shape")) + "."


def partial_batch(batch, vocabulary, seed, step):
    """Use a step-local RNG so augmentation neither changes noise nor needs RNG state."""
    images, ids, valid = batch
    generator = torch.Generator().manual_seed(seed + 100_000 + step)
    encoded = []
    for sequence, mask in zip(ids, valid):
        words = [vocabulary.tokens[index] for index in sequence[mask][1:-1].tolist()]
        caption = " ".join(words).replace(" ,", ",").replace(" .", ".")
        encoded.append(vocabulary.encode(partial_caption(caption, generator)))
    return images, torch.stack([torch.from_numpy(pair[0]) for pair in encoded]), torch.stack(
        [torch.from_numpy(pair[1]) for pair in encoded])


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("train", "evaluate"):
        raise SystemExit("Usage: partial_caption_ablation train partial [trainer args] | evaluate {full,face} [evaluator args]")
    action, style, arguments = sys.argv[1], sys.argv[2], sys.argv[3:]
    source_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    output = Path(arguments[arguments.index("--output") + 1])
    if (output / "experiment.json").exists():
        raise ValueError("Use a new experiment output directory")
    protocol = {"action": action, "style": style, "source_sha256": source_hash, "arguments": arguments}
    if action == "train":
        if style != "partial":
            raise ValueError("The full-caption control uses the unchanged standard trainer")
        args = train_unconditional.build_parser().parse_args(arguments)
        if not args.conditional:
            raise ValueError("Partial captions require conditional training")
        step = 0
        if args.resume:
            previous = json.loads((args.resume.parent / "experiment.json").read_text())
            if previous["style"] != style or previous["source_sha256"] != source_hash:
                raise ValueError("Resume must use the same partial-caption experiment")
            step = torch.load(args.resume, map_location="cpu", weights_only=True)["step"]
        vocabulary = Vocabulary.load(args.vocab)

        def prepare_partial(model, batch, device):
            nonlocal step
            batch = partial_batch(batch, vocabulary, args.seed, step)
            step += 1
            return prepare_batch(model, batch, device)

        # Only the trainer's batch preparation changes; validation retains full text.
        train_unconditional.prepare_batch = prepare_partial
        protocol["policy"] = {"full_probability": .5, "partial_clause_count": "uniform 1..17",
                              "subset": "uniform without replacement, original order",
                              "augmentation_seed": "training seed + 100000 + completed steps",
                              "validation_captions": "full"}
        output.mkdir(parents=True, exist_ok=True)
        (output / "experiment.json").write_text(json.dumps(protocol, indent=2) + "\n")
        train_unconditional.train(args)
    else:
        if style not in ("full", "face"):
            raise ValueError("Evaluation style must be full or face")
        checkpoint = Path(arguments[arguments.index("--checkpoint") + 1])
        training_path = checkpoint.parent / "experiment.json"
        training = json.loads(training_path.read_text()) if training_path.exists() else {}
        if training.get("style") == "partial" and training["source_sha256"] != source_hash:
            raise ValueError("Training and evaluation must use the same experiment source")
        protocol["training_protocol"] = training
        if style == "face":
            evaluate_conditioning.caption_from_attributes = face_caption
        output.mkdir(parents=True, exist_ok=True)
        (output / "experiment.json").write_text(json.dumps(protocol, indent=2) + "\n")
        sys.argv = [sys.argv[0], *arguments]
        evaluate_conditioning.main()


if __name__ == "__main__":
    main()
