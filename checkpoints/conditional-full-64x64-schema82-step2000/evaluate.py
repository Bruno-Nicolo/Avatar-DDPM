"""Evaluate the declared final checkpoint on validation prompts only."""
import json
from pathlib import Path

import torch

from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.evaluate_conditioning import validation_caption_effect
from avatar_diffusion.evaluate_prompt_edits import evaluate as evaluate_edits
from avatar_diffusion.sample_conditional import load_model

ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parent.parent


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model, vocabulary, saved = load_model(ARTIFACT / 'checkpoint.pt')
    assert saved['step'] == 2000 and vocabulary.max_length == 82
    dataset = AvatarDataset(ARTIFACT / 'manifest.json', ROOT / 'data/raw/cartoonset10k',
                            'validation', vocabulary=vocabulary)
    assert dataset.names == saved['validation_images'] and len(dataset) == 969
    result = validation_caption_effect(model, dataset)
    (ARTIFACT / 'caption-effect.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    del model
    evaluate_edits(ARTIFACT / 'checkpoint.pt', ARTIFACT / 'manifest.json',
                   ROOT / 'data/raw/cartoonset10k', ARTIFACT / 'prompt-edits')


if __name__ == '__main__':
    main()
