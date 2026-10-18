"""Test pooled text in residual time embeddings, without changing the demo model.

Run `train` or `evaluate`, followed by the shared trainer/evaluator arguments.
The existing 8x8 cross-attention remains; one zero-initialized projection adds
pooled text to the time vector used by every residual block.
"""

import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

from avatar_diffusion import evaluate_conditioning, sample_conditional, train as trainer
from avatar_diffusion.ddpm import timestep_embedding
from avatar_diffusion.reference_model import ReferenceConditionalUNet as ConditionalUNet


class TimeConditionedUNet(ConditionalUNet):
    """Inject mean valid-token features into the existing residual time pathway."""

    def __init__(self, vocabulary_size, max_length, base_channels=32):
        super().__init__(vocabulary_size, max_length, base_channels)
        self.text_to_time = nn.Linear(64, base_channels * 4, bias=False)
        nn.init.zeros_(self.text_to_time.weight)

    def forward(self, image, timesteps, context):
        if image.ndim != 4 or image.shape[1:] != (3, 32, 32):
            raise ValueError("Expected images with shape (batch, 3, 32, 32)")
        tokens, valid = context
        pooled = tokens.masked_fill(~valid[..., None], 0).sum(1) / valid.sum(1, keepdim=True)
        time = self.time(timestep_embedding(timesteps, self.input.out_channels)) + self.text_to_time(pooled)
        positioned = torch.cat((image, self.coordinates.expand(image.shape[0], -1, -1, -1)), dim=1)
        high = self.down32(self.input(positioned), time)
        low = self.down16(self.downsample(high), time)
        middle = self.condition(self.middle(self.downsample(low), time), context)
        low = self.up16(torch.cat((F.interpolate(middle, scale_factor=2, mode="nearest"), low), dim=1), time)
        high = self.up32(torch.cat((F.interpolate(low, scale_factor=2, mode="nearest"), high), dim=1), time)
        return self.output(high)


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "evaluate"):
        raise SystemExit("Usage: python -m experiments.time_conditioning_ablation {train,evaluate} [arguments]")
    action, arguments = sys.argv[1], sys.argv[2:]
    output = Path(arguments[arguments.index("--output") + 1])
    protocol = {"conditioning": "8x8_attention_and_pooled_text_to_time", "action": action,
                "arguments": arguments, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if (output / "experiment.json").exists():
        raise ValueError("Use a new experiment output directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment.json").write_text(json.dumps(protocol, indent=2) + "\n")
    if action == "train":
        trainer.ConditionalUNet = TimeConditionedUNet
        args = trainer.build_parser().parse_args(arguments)
        if not args.conditional or args.resume:
            raise ValueError("The conditioning ablation requires conditional training from scratch")
        trainer.train(args)
    else:
        checkpoint = Path(arguments[arguments.index("--checkpoint") + 1])
        training_protocol = json.loads((checkpoint.parent / "experiment.json").read_text())
        if training_protocol["source_sha256"] != protocol["source_sha256"]:
            raise ValueError("Training and evaluation must use the same conditioning experiment")
        sample_conditional.ReferenceConditionalUNet = TimeConditionedUNet
        sys.argv = [sys.argv[0], *arguments]
        evaluate_conditioning.main()


if __name__ == "__main__":
    main()
