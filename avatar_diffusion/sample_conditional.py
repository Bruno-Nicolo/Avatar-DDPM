"""Generate a 32×32 avatar from a prompt and seed using a trained checkpoint."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.conditional_unet import ConditionalUNet
from avatar_diffusion.reference_model import ReferenceConditionalUNet


def _load_model(path: Path, reference: bool):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    if reference:
        if "architecture" in config:
            raise ValueError("Reference loading requires an original SiLU checkpoint")
        denoiser_class = ReferenceConditionalUNet
    elif config.get("architecture") != "gelu_course":
        raise ValueError("Expected a GELU course checkpoint; use --reference for original SiLU weights")
    else:
        denoiser_class = ConditionalUNet
    text = config["text"]
    vocabulary = Vocabulary(tuple(text["tokens"]), text["max_length"])
    denoiser = denoiser_class(len(vocabulary.tokens), vocabulary.max_length, config["base_channels"])
    model = DDPM(denoiser, config["timesteps"])
    model.load_state_dict(saved["model"])
    return model.eval(), vocabulary, saved


def load_model(path: Path):
    """Load only the GELU architecture recorded by a new training run."""
    return _load_model(path, reference=False)


def load_reference_model(path: Path):
    """Reconstruct a historical SiLU checkpoint for explicit comparisons."""
    return _load_model(path, reference=True)


def save_image(image: torch.Tensor, path: Path) -> None:
    """Save a CHW image normalized to [-1, 1] as an RGB PNG."""
    pixels = ((image + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


@torch.no_grad()
def sample_prompt(model, vocabulary, prompt: str, seed: int):
    """Use the same CPU noise stream for a chosen seed, independently of prompt."""
    ids, valid = (torch.from_numpy(value)[None] for value in vocabulary.encode(prompt))
    context = model.denoiser.encode_text(ids, valid)
    return model.sample(torch.Generator().manual_seed(seed), context)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/runs/prompt.png"))
    parser.add_argument("--reference", action="store_true", help="Explicitly load original SiLU weights")
    args = parser.parse_args()
    torch.set_num_threads(4)
    loader = load_reference_model if args.reference else load_model
    model, vocabulary, _ = loader(args.checkpoint)
    image = sample_prompt(model, vocabulary, args.prompt, args.seed)
    save_image(image, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
