"""Evaluate the fixed 64x64 checkpoint on the existing 32x32 benchmark selections."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from avatar_diffusion.evaluate_quality import evaluate as quality
from avatar_diffusion.evaluate_diversity import evaluate as diversity

ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parent.parent
RUN = ROOT / 'data/runs/64x64/conditional-quality-schema82-step5000'


def quality_grid(directory, selection, destination):
    """Display every one of the first sixteen declared source/sample pairs."""
    sheet = Image.new('RGB', (832, 528), 'white')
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
    protocol = json.loads((ARTIFACT / 'protocol.json').read_text())
    checkpoint, manifest = (ROOT / protocol[key] for key in ('checkpoint', 'manifest'))
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == protocol['checkpoint_sha256']
    for split in ('test', 'compositional_ood'):
        directory = RUN / split
        result = quality(checkpoint, manifest, ROOT / 'data/raw/cartoonset10k', directory,
                         split, 256, (ROOT / protocol['selection']['excluded_metrics'],))
        assert result['records'] == protocol['selection']['records'][split]
        assert result['feature_extractor_weights_sha256'] == protocol['kid']['weights_sha256']
        selection = json.loads((directory / 'selection.json').read_text())
        for label, value in (('kid', result), ('selection', selection)):
            (ARTIFACT / f'{split}-{label}.json').write_text(json.dumps(value, indent=2) + '\n')
        quality_grid(directory, selection, ARTIFACT / f'{split}-examples.png')
    diversity(checkpoint, ARTIFACT / 'test-selection.json', ROOT / 'data/raw/cartoonset10k',
              ARTIFACT / 'diversity', prompts=16, seeds=8)
    with Image.open(ARTIFACT / 'diversity/examples.png') as sheet:
        for first in (0, 4, 8, 12):
            sheet.crop((0, first * 88, sheet.width, (first + 4) * 88)).save(
                ARTIFACT / 'diversity' / f'examples-{first:02d}-{first+3:02d}.png')


if __name__ == '__main__':
    main()
