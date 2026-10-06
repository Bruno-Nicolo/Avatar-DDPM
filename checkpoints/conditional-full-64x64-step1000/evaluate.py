"""Evaluate the fixed final full-split checkpoint with existing project evaluators."""
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.evaluate_conditioning import validation_caption_effect
from avatar_diffusion.evaluate_prompt_edits import evaluate as evaluate_edits
from avatar_diffusion.evaluate_quality import evaluate as evaluate_quality
from avatar_diffusion.sample_conditional import load_model

ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parent.parent
RAW = ROOT / 'data/raw/cartoonset10k'
RUN = ROOT / 'data/runs/64x64/conditional-full-step1000-supported-captions-evaluation'


def quality_grid(directory, selection, destination):
    """Show the first sixteen declared prompt/seed pairs without visual selection."""
    sheet = Image.new('RGB', (8 * 104, 4 * 132), 'white')
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(selection['records'][:16]):
        row, column = divmod(index, 4)
        for offset, kind in enumerate(('real', 'generated')):
            left, top = (column * 2 + offset) * 104, row * 132
            with Image.open(directory / kind / f'{index:04d}.png') as image:
                sheet.paste(image.resize((96, 96), Image.Resampling.NEAREST), (left, top))
            draw.text((left, top + 98), f"{'source' if offset == 0 else 'sample'} {index}", fill='black')
            draw.text((left, top + 112), f"seed {record['seed']}", fill='black')
    sheet.save(destination)


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model, vocab, saved = load_model(ARTIFACT / 'checkpoint.pt')
    protocol = json.loads((ARTIFACT / 'protocol.json').read_text())
    assert saved['step'] == protocol['training']['steps']
    assert hashlib.sha256((ARTIFACT / 'manifest.json').read_bytes()).hexdigest() == saved['config']['manifest_sha256']
    dataset = AvatarDataset(ARTIFACT / 'manifest.json', RAW, 'validation', vocabulary=vocab)
    assert dataset.names == saved['validation_images'] and len(dataset) == 969
    result = validation_caption_effect(model, dataset)
    (ARTIFACT / 'caption-effect.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    evaluate_edits(ARTIFACT / 'checkpoint.pt', ARTIFACT / 'manifest.json', RAW, ARTIFACT / 'prompt-edits')
    del model
    for split in ('test', 'compositional_ood'):
        directory = RUN / split
        metrics = evaluate_quality(ARTIFACT / 'checkpoint.pt', ARTIFACT / 'manifest.json', RAW,
                                   directory, split, 256, (ARTIFACT / 'unsupported-prompts.json',))
        selection = json.loads((directory / 'selection.json').read_text())
        for label, value in (('kid', metrics), ('selection', selection)):
            (ARTIFACT / f'{split}-{label}.json').write_text(json.dumps(value, indent=2) + '\n')
        quality_grid(directory, selection, ARTIFACT / f'{split}-examples.png')


if __name__ == '__main__':
    main()
