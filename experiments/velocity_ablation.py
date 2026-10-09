"""Test velocity prediction with the unchanged conditional U-Net and noise schedule.

Load these weights through this module: their denoiser predicts velocity, not
noise. The experimental protocol records the objective and source hash.
"""

import hashlib
import json
from pathlib import Path
import sys

from torch.nn import functional as F

from avatar_diffusion import evaluate_conditioning, sample_conditional, train_unconditional
from avatar_diffusion.ddpm import DDPM


class VelocityDDPM(DDPM):
    """Train on v = sqrt(alpha_bar) * noise - sqrt(1-alpha_bar) * clean."""

    def loss(self, clean, timesteps, noise, context=None):
        cumulative = self.cumulative_alphas[timesteps, None, None, None]
        target = cumulative.sqrt() * noise - (1 - cumulative).sqrt() * clean
        velocity = super().predict(self.noisy_image(clean, timesteps, noise), timesteps, context)
        return F.mse_loss(velocity, target)

    def predict(self, image, timesteps, context=None):
        """Convert the velocity output to noise for the shared ancestral sampler."""
        cumulative = self.cumulative_alphas[timesteps, None, None, None]
        velocity = super().predict(image, timesteps, context)
        return cumulative.sqrt() * velocity + (1 - cumulative).sqrt() * image


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "evaluate"):
        raise SystemExit("Usage: python -m experiments.velocity_ablation {train,evaluate} [arguments]")
    action, arguments = sys.argv[1], sys.argv[2:]
    output = Path(arguments[arguments.index("--output") + 1])
    protocol = {"objective": "velocity_mse", "action": action, "arguments": arguments,
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if (output / "experiment.json").exists():
        raise ValueError("Use a new experiment output directory")
    output.mkdir(parents=True, exist_ok=True)
    (output / "experiment.json").write_text(json.dumps(protocol, indent=2) + "\n")
    if action == "train":
        train_unconditional.DDPM = VelocityDDPM
        args = train_unconditional.build_parser().parse_args(arguments)
        if not args.conditional or args.resume:
            raise ValueError("The velocity ablation requires conditional training from scratch")
        train_unconditional.train(args)
    else:
        checkpoint = Path(arguments[arguments.index("--checkpoint") + 1])
        training_protocol = json.loads((checkpoint.parent / "experiment.json").read_text())
        if training_protocol["source_sha256"] != protocol["source_sha256"]:
            raise ValueError("Training and evaluation must use the same velocity experiment")
        sample_conditional.DDPM = VelocityDDPM
        sys.argv = [sys.argv[0], *arguments]
        evaluate_conditioning.main()


if __name__ == "__main__":
    main()
