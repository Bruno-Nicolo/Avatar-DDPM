"""Show the first sixteen declared records of the second withheld pair."""
import json
from pathlib import Path

from PIL import Image, ImageDraw

ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parent.parent
RUN = ROOT / 'data/runs/64x64/conditional-quality-schema82-step5000/compositional_ood'


def main():
    selection = json.loads((ARTIFACT / 'compositional_ood-selection.json').read_text())
    sheet = Image.new('RGB', (832, 528), 'white')
    draw = ImageDraw.Draw(sheet)
    for position, index in enumerate(range(128, 144)):
        record = selection['records'][index]
        row, column = divmod(position, 4)
        for offset, kind in enumerate(('real', 'generated')):
            left, top = (column * 2 + offset) * 104, row * 132
            with Image.open(RUN / kind / f'{index:04d}.png') as image:
                sheet.paste(image.resize((96, 96), Image.Resampling.NEAREST), (left, top))
            draw.text((left, top + 98), f"{'source' if offset == 0 else 'sample'} {index}", fill='black')
            draw.text((left, top + 112), f"seed {record['seed']}", fill='black')
    sheet.save(ARTIFACT / 'compositional_ood-second-pair-examples.png')


if __name__ == '__main__':
    main()
