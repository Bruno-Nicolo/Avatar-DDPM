"""Retain every prior/final paired validation sample in side-by-side sheets."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parent.parent


def main():
    protocol = json.loads((ARTIFACT / 'protocol.json').read_text())
    start = ROOT / protocol['starting_directory']
    old_selection = json.loads((start / 'prompt-edits/selection.json').read_text())
    new_selection = json.loads((ARTIFACT / 'prompt-edits/selection.json').read_text())
    for field in ('cases', 'sources', 'generation_seeds', 'sample_order', 'manifest_sha256'):
        assert old_selection[field] == new_selection[field], field
    for seed in (0, 1):
        for first in (0, 4):
            name = f'pairs-seed{seed}-{first:02d}-{first+3:02d}.png'
            with Image.open(start / 'prompt-edits' / name) as old, Image.open(ARTIFACT / 'prompt-edits' / name) as new:
                assert old.size == new.size
                sheet = Image.new('RGB', (old.width + new.width, old.height + 24), 'white')
                sheet.paste(old, (0, 24)); sheet.paste(new, (old.width, 24))
                draw = ImageDraw.Draw(sheet)
                draw.text((4, 4), '2,000 updates', fill='black')
                draw.text((old.width + 4, 4), '5,000 updates', fill='black')
                sheet.save(ARTIFACT / ('comparison-' + name))
    result = {'same_prompts_source_hashes_and_seeds': True, 'all_prior_and_final_samples_retained': True,
              'samples_per_checkpoint': 48, 'starting_step': 2000, 'final_step': 5000,
              'caption_effect': {'step2000': json.loads((start / 'caption-effect.json').read_text()),
                                 'step5000': json.loads((ARTIFACT / 'caption-effect.json').read_text())},
              'prompt_edits': {'step2000': json.loads((start / 'prompt-edits/metrics.json').read_text()),
                               'step5000': json.loads((ARTIFACT / 'prompt-edits/metrics.json').read_text())},
              'semantic_accuracy_measured': False}
    (ARTIFACT / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({step: result['prompt_edits'][step]['mean_pixel_rmse'] for step in ('step2000', 'step5000')}, indent=2))


if __name__ == '__main__':
    main()
