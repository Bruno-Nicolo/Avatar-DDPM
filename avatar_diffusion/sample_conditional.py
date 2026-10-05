"""Generate an avatar at the checkpoint resolution from a prompt and seed using a trained checkpoint."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.text_encoder import ConditionalUNet, DualResolutionConditionalUNet, MultiScaleConditionalUNet, conditioning_name


def load_model(path: Path):
    """Load the trained encoder, U-Net, schedule, and checkpoint vocabulary on CPU."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    text = config["text"]
    vocabulary = Vocabulary(tuple(text["tokens"]), text["max_length"])
    size = config["image_size"]
    architecture = {conditioning_name(kind, size): model_type
                    for kind, model_type in (("attention", ConditionalUNet),
                                             ("attention-dual", DualResolutionConditionalUNet),
                                             ("multiscale-film", MultiScaleConditionalUNet))}[text["conditioning"]]
    model = DDPM(architecture(len(vocabulary.tokens), vocabulary.max_length,
                              config["base_channels"], size), config["timesteps"])
    model.load_state_dict(saved["model"])
    return model.eval(), vocabulary, saved


@torch.no_grad()
def sample_prompt(model, vocabulary, prompt: str, seed: int):
    """Use the same CPU noise stream for a chosen seed, independently of prompt."""
    ids, valid = (torch.from_numpy(value)[None] for value in vocabulary.encode(prompt))
    context = model.denoiser.encode_text(ids, valid)
    return model.sample(1, torch.device("cpu"), torch.Generator().manual_seed(seed), context)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/runs/prompt.png"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, vocabulary, _ = load_model(args.checkpoint)
    image = sample_prompt(model, vocabulary, args.prompt, args.seed)
    pixels = ((image + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
