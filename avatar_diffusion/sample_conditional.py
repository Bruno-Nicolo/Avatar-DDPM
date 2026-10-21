"""Generate a 32×32 avatar from a prompt and seed using a trained checkpoint."""

from pathlib import Path

import torch
from PIL import Image

from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.conditional_unet import ConditionalUNet


def load_model(path: Path):
    """Rebuild the network and tokenizer from the checkpoint before restoring weights."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    # Token IDs must match training: rebuild the vocabulary from the saved token order.
    text = config["text"]
    vocabulary = Vocabulary(tuple(text["tokens"]), text["max_length"])
    denoiser = ConditionalUNet(len(vocabulary.tokens), vocabulary.max_length, config["base_channels"])
    model = DDPM(denoiser, config["timesteps"])
    model.load_state_dict(saved["model"])
    return model.eval(), vocabulary, saved


def save_image(image: torch.Tensor, path: Path) -> None:
    """Save a CHW image normalized to [-1, 1] as an RGB PNG."""
    # Convert [-1, 1] floats to [0, 255] bytes and move channels last for Pillow.
    pixels = ((image + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


@torch.no_grad()
def sample_prompt(model, vocabulary, prompt: str, seed: int):
    """Use the same CPU noise stream for a chosen seed, independently of prompt."""
    # [None] adds a batch dimension: one prompt becomes a (1, sequence_length) tensor.
    ids, valid = (torch.from_numpy(value)[None] for value in vocabulary.encode(prompt))
    # Encode the requested text once; every denoising step reuses this context.
    context = model.denoiser.encode_text(ids, valid)
    # A dedicated generator fixes the noise stream; [0] extracts the single image.
    return model.sample(torch.Generator().manual_seed(seed), context)[0]
