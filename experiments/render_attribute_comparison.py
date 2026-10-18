"""Render matched exact-caption edits for a blind qualitative review after training."""

import argparse
import json
from pathlib import Path
import random
import textwrap

from PIL import Image, ImageDraw
import torch

from avatar_diffusion.attribute_conditioning import FIELDS, LABELS, semantic_targets
from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import read_attributes
from avatar_diffusion.reproducibility import configure
from avatar_diffusion.sample_conditional import load_model, sample_prompt
from experiments.local_attribute_conditioning import ROOT, digest, edited_attributes, verify_sources, write_json


def thumbnail(pixels):
    values = ((pixels.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(values).resize((128, 128), Image.Resampling.NEAREST)


def render_short(run, output):
    """Keep the existing short-panel A/B order hidden and print every exact request."""
    requests = json.loads((run / 'short-requests.json').read_text())
    declared = json.loads((ROOT / 'experiments/results/color-conditioning-protocol.json').read_text())['short_panel']
    expected = [{**request, 'seed': seed} for request in declared['requests'] for seed in declared['seeds']]
    if requests != expected:
        raise ValueError('Short review requests differ from the declared exact prompts')
    pixels = torch.load(run / 'short-samples.pt', weights_only=True)
    if tuple(pixels.shape) != (2, 32, 3, 32, 32):
        raise ValueError('Expected both models and the declared32 short cases')
    output.mkdir()
    for start in range(0, len(requests), 4):
        lines = textwrap.wrap(requests[start]['prompt'], 53)
        top = 48 + 12*len(lines)
        canvas = Image.new('RGB', (288, top + 4*152), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, line in enumerate(lines):
            draw.text((8, 4+12*j), line, fill='black')
        draw.text((8, top-20), 'A', fill='black')
        draw.text((152, top-20), 'B', fill='black')
        for row, index in enumerate(range(start, start+4)):
            y = top + row*152
            draw.text((8, y), f'case{index}, seed{requests[index]["seed"]}', fill='black')
            for column in range(2):
                canvas.paste(thumbnail(pixels[column,index]), (8+column*144, y+16))
        canvas.save(output / f'request-{start//4+1:02d}.png')
    write_json(output / 'requests.json', {
        'cases': requests, 'scoring': declared['scoring'], 'historical_gate': declared['gate'],
        'comparison': 'Check the run protocol for arm definitions; this is not a comparison with the historical demo.',
        'reported_case_index': declared['reported_case_index'],
        'pixels_sha256': digest(run / 'short-samples.pt'),
        'column_key_file': str(run / 'short-column-key.json'),
        'warning': 'Short A/B mapping is separate from the full-attribute sheets. Record ratings before opening either key.',
    })


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    verify_sources(protocol)
    configure(42, 4)
    reports = {role: json.loads((args.run / f'semantics-{role}/metrics.json').read_text())
               for role in ('control', 'candidate')}
    for role, report in reports.items():
        if (report['training_steps'] != protocol['generator_training']['steps'] or report['training_examples_seen'] != protocol['generator_training']['examples_seen']
                or report['checkpoint_sha256'] != digest(args.run / role / 'checkpoint.pt')):
            raise ValueError('Only the declared final evaluated checkpoint may be rendered')
    rows = reports['control']['rows']
    if len(rows) != len(reports['candidate']['rows']):
        raise ValueError('Visual evaluation cases differ')
    for a, b in zip(rows, reports['candidate']['rows']):
        if any(a[key] != b[key] for key in ('image', 'seed', 'field', 'prompts', 'targets')):
            raise ValueError('Actual visual prompts or targets are not paired')
    samples = {role: torch.load(args.run / f'semantics-{role}/samples.pt', weights_only=True)
               for role in reports}
    if any(len(value) != len(rows) for value in samples.values()):
        raise ValueError('Image count differs from recorded requests')
    selected_names = list(dict.fromkeys(row['image'] for row in rows))[:8]
    selected = [i for i, row in enumerate(rows) if row['seed'] == 0 and row['image'] in selected_names]
    args.output.mkdir(parents=True, exist_ok=False)
    originals = {}
    for role in reports:
        model, vocab, _ = load_model(args.run / role / 'checkpoint.pt')
        for i in selected:
            row = rows[i]
            key = (role, row['image'])
            if key not in originals:
                originals[key] = sample_prompt(model, vocab, row['prompts'][0], 0)
        del model
    order = ['control', 'candidate']
    random.Random(7098).shuffle(order)
    manifest = json.loads((ROOT / protocol['manifest']).read_text())
    pages = []
    for field in FIELDS:
        indices = [i for i in selected if rows[i]['field'] == field]
        for offset in range(0, len(indices), 4):
            cases = []
            for i in indices[offset:offset+4]:
                row = rows[i]
                original = read_attributes((ROOT / protocol['data_root'] / row['image']).with_suffix('.csv'))
                edited = edited_attributes(original, field, manifest)
                if row['prompts'] != [caption_from_attributes(original), caption_from_attributes(edited)]:
                    raise ValueError('Panel requests do not match actual evaluated caption text')
                if row['targets'] != semantic_targets(edited):
                    raise ValueError('Panel target differs from evaluated target')
                actual = FIELDS.index(field)
                before, after = semantic_targets(original)[actual], row['targets'][actual]
                lines = [textwrap.wrap(text, 90) for text in row['prompts']]
                cases.append((i, lines, 192 + 12 * sum(map(len, lines)),
                              f'{field}: {LABELS[field][before]} -> {LABELS[field][after]}'))
            canvas = Image.new('RGB', (560, 28 + sum(case[2] for case in cases)), 'white')
            draw = ImageDraw.Draw(canvas)
            for x, title in zip((8, 144, 280, 416), ('A original', 'A edited', 'B original', 'B edited')):
                draw.text((x, 6), title, fill='black')
            y = 28
            for i, lines, height, title in cases:
                row = rows[i]
                draw.text((8, y), title, fill='black')
                for j, line in enumerate(lines[0]):
                    draw.text((8, y + 16 + 12*j), line, fill='black')
                image_y = y + 24 + 12*len(lines[0])
                for column, role in enumerate(order):
                    canvas.paste(thumbnail(originals[(role, row['image'])]), (8 + column*272, image_y))
                    canvas.paste(thumbnail(samples[role][i]), (144 + column*272, image_y))
                for j, line in enumerate(lines[1]):
                    draw.text((8, image_y + 136 + 12*j), line, fill='black')
                y += height
            name = f'{field}-{offset//4+1:02d}.png'
            canvas.save(args.output / name)
            pages.append({'file': name, 'rows': [{key: rows[case[0]][key] for key in ('image', 'seed', 'field', 'prompts', 'targets')}
                                               for case in cases]})
    write_json(args.output / 'requests.json', {
        'selection': 'first8 recorded validation IDs, seed0; qualitative subset', 'pages': pages,
        'renderer_sha256': digest(Path(__file__)), 'protocol_sha256': digest(args.protocol),
        'checkpoints': {letter: reports[role]['checkpoint_sha256'] for letter, role in zip(('A', 'B'), order)},
    })
    write_json(args.output / 'column-key.json', {'A': order[0], 'B': order[1]})
    render_short(args.run, args.output / 'short')
    print('Saved', len(pages), 'matched sheets with full actual original and edited prompt text', flush=True)


if __name__ == '__main__':
    main()
