"""Compare full captions with visible major attributes, without changing the model.

Run as a module with either `train STYLE` or `evaluate STYLE`, followed by the
arguments of train_unconditional or evaluate_conditioning. Experimental weights
must be sampled with the same caption style; they are not demo replacements.
"""

import hashlib
import json
from pathlib import Path
import sys

from avatar_diffusion import dataset, evaluate_conditioning, train_unconditional
from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import caption_from_attributes


VISIBLE_FIELDS = ("face_color", "face_shape", "eye_color", "facial_hair",
                  "glasses", "glasses_color", "hair", "hair_color")


def visible_caption(attributes):
    """Describe major attributes, omitting colors of absent glasses or hair."""
    caption_from_attributes(attributes)  # Validate the complete metadata first.
    parts = [ATTRIBUTE_LABELS[field][attributes[field]] for field in VISIBLE_FIELDS
             if not (field == "glasses_color" and attributes["glasses"] == 11)
             and not (field == "hair_color" and attributes["hair"] == 0)]
    return "a cartoon avatar with " + ", ".join(parts) + "."


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("train", "evaluate") or sys.argv[2] not in ("full", "visible"):
        raise SystemExit("Usage: python -m experiments.caption_ablation {train,evaluate} {full,visible} [arguments]")
    action, style = sys.argv[1:3]
    if style == "visible":
        dataset.caption_from_attributes = visible_caption
        evaluate_conditioning.caption_from_attributes = visible_caption
    arguments = sys.argv[3:]
    output = Path(arguments[arguments.index("--output") + 1])
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"caption_style": style, "action": action, "arguments": arguments,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    protocol_path = output / "experiment.json"
    if protocol_path.exists():
        raise ValueError("Use a new experiment output directory")
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    if action == "train":
        args = train_unconditional.build_parser().parse_args(arguments)
        if not args.conditional or args.resume:
            raise ValueError("Caption ablations require conditional training from scratch")
        train_unconditional.train(args)
    else:
        checkpoint = Path(arguments[arguments.index("--checkpoint") + 1])
        training_protocol = json.loads((checkpoint.parent / "experiment.json").read_text())
        if training_protocol["caption_style"] != style or training_protocol["source_sha256"] != protocol["source_sha256"]:
            raise ValueError("Training and evaluation must use the same caption experiment")
        sys.argv = [sys.argv[0], *arguments]
        evaluate_conditioning.main()


if __name__ == "__main__":
    main()
