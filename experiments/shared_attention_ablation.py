"""Reuse the existing text attention at 16x16 and 8x8 without extra weights.

Run train/evaluate with the shared trainer/evaluator arguments. Load experimental
checkpoints through this module because the unchanged state-dict shapes do not
identify the additional conditioning application.
"""

import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from avatar_diffusion import evaluate_conditioning, sample_conditional, train as trainer
from avatar_diffusion.ddpm import timestep_embedding
from avatar_diffusion.reference_model import ReferenceConditionalUNet as ConditionalUNet


class SharedAttentionUNet(ConditionalUNet):
    """Condition the 16x16 skip features and 8x8 bottleneck with shared attention."""

    def forward(self, image, timesteps, context):
        if image.ndim != 4 or image.shape[1:] != (3, 32, 32):
            raise ValueError("Expected images with shape (batch, 3, 32, 32)")
        time = self.time(timestep_embedding(timesteps, self.input.out_channels))
        positioned = torch.cat((image, self.coordinates.expand(image.shape[0], -1, -1, -1)), dim=1)
        high = self.down32(self.input(positioned), time)
        low = self.condition(self.down16(self.downsample(high), time), context)
        middle = self.condition(self.middle(self.downsample(low), time), context)
        low = self.up16(torch.cat((F.interpolate(middle, scale_factor=2, mode="nearest"), low), dim=1), time)
        high = self.up32(torch.cat((F.interpolate(low, scale_factor=2, mode="nearest"), high), dim=1), time)
        return self.output(high)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "evaluate"):
        raise SystemExit("Usage: python -m experiments.shared_attention_ablation {train,evaluate} [arguments]")
    action, arguments = sys.argv[1], sys.argv[2:]
    output = Path(arguments[arguments.index("--output") + 1])
    protocol = {"conditioning": "shared_cross_attention_16x16_and_8x8", "action": action,
                "arguments": arguments, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if (output / "experiment.json").exists():
        raise ValueError("Use a new experiment output directory")
    if action == "train":
        args = trainer.build_parser().parse_args(arguments)
        if not args.conditional or args.resume:
            raise ValueError("The shared-attention ablation requires conditional training from scratch")
    else:
        checkpoint = Path(arguments[arguments.index("--checkpoint") + 1])
        training_protocol = json.loads((checkpoint.parent / "experiment.json").read_text())
        if training_protocol["source_sha256"] != protocol["source_sha256"]:
            raise ValueError("Training and evaluation must use the same shared-attention experiment")
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment.json").write_text(json.dumps(protocol, indent=2) + "\n")
    if action == "train":
        trainer.ConditionalUNet = SharedAttentionUNet
        trainer.train(args)
    else:
        sample_conditional.ReferenceConditionalUNet = SharedAttentionUNet
        sys.argv = [sys.argv[0], *arguments]
        evaluate_conditioning.main()


if __name__ == "__main__":
    main()
