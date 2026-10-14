"""Generate one avatar for the demo from a prompt and a seed."""

import argparse
from pathlib import Path
from uuid import uuid4

import torch
from PIL import Image

from avatar_diffusion.sample_conditional import load_model, sample_prompt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = PROJECT_ROOT / "checkpoints/conditional-corrected-labels-1024-32x32-step32000/checkpoint.pt"
OUTPUT_DIR = PROJECT_ROOT / "data/runs/demo"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Avatar description")
    parser.add_argument("seed", type=int, help="Generation seed")
    args = parser.parse_args()

    torch.set_num_threads(4)
    model, vocabulary, _ = load_model(CHECKPOINT)
    image = sample_prompt(model, vocabulary, args.prompt, args.seed)
    pixels = ((image + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output = OUTPUT_DIR / f"{uuid4().hex}.png"
    Image.fromarray(pixels).save(output)
    print(output, flush=True)


if __name__ == "__main__":
    main()
