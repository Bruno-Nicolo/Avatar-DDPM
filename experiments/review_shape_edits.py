"""Prepare label-hidden shape-edit sheets and audit frozen-probe gamma sensitivity."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.reference_model import ReferenceAttributeProbe as AttributeProbe
from experiments.shape_probe_ablation import gamma_transform


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_rows(control, candidate):
    """Require matching validation requests before selecting seeds zero and one."""
    if control['split'] != 'validation' or candidate['split'] != 'validation':
        raise ValueError('Use validation reports only')
    if control['attribute_probe_sha256'] != candidate['attribute_probe_sha256']:
        raise ValueError('Probe hashes differ')
    if control['manifest_sha256'] != candidate['manifest_sha256']:
        raise ValueError('Manifest hashes differ')
    keys = ('image', 'seed', 'next_seed', 'captions', 'requested', 'edited_color', 'edited_shape')
    a, b = control['rows'], candidate['rows']
    if len(a) != len(b) or any(any(x[key] != y[key] for key in keys) for x, y in zip(a, b)):
        raise ValueError('Reports contain different paired requests')
    identities = [(row['image'], row['seed']) for row in a]
    if len(identities) != len(set(identities)):
        raise ValueError('Duplicate prompt/seed')
    names = list(dict.fromkeys(row['image'] for row in a))
    selected = [i for i, row in enumerate(a) if row['seed'] in (0, 1)]
    if len(selected) != 2 * len(names):
        raise ValueError('Each prompt must have seeds zero and one')
    return selected


@torch.no_grad()
def prepare(control_dir, candidate_dir, probe_path, output):
    """Freeze selection, anonymize pair order, and preserve source hashes."""
    if output.exists():
        raise ValueError('Use a new output directory')
    dirs = (control_dir, candidate_dir)
    reports = [json.loads((p / 'metrics.json').read_text()) for p in dirs]
    selected = paired_rows(*reports)
    probe_hash = sha(probe_path)
    if probe_hash != reports[0]['attribute_probe_sha256']:
        raise ValueError('Probe differs from evaluation')
    images = [torch.load(p / 'samples.pt', map_location='cpu', weights_only=True) for p in dirs]
    for report, batch in zip(reports, images):
        if batch.shape != (4 * len(report['rows']), 3, 32, 32) or not torch.isfinite(batch).all():
            raise ValueError('Invalid saved sample tensor')
    output.mkdir(parents=True)
    protocol = {'models': [r['checkpoint_sha256'] for r in reports],
                'selection': 'All 16 existing validation prompts, seeds 0 and 1; no visual selection',
                'task': 'Compare visible face outline only; ignore color, hair, eyes and accessories',
                'labels': ['same', 'different', 'uncertain'],
                'uncertain': 'Use when the face boundary is obscured or too poorly defined',
                'controls': '16 identical pairs and 16 global gamma-0.7 pairs; fixed spatial coordinates',
                'random_seed': 20261010, 'reviewer': 'Assistant visual review; exploratory, not human validation',
                'decision': 'No automatic promotion or replacement of frozen acceptance gates',
                'source_sha256': sha(Path(__file__)), 'probe_sha256': probe_hash,
                'inputs': {str(p / name): sha(p / name) for p in dirs for name in ('metrics.json', 'samples.pt')},
                'limitations': ['Model labels hidden, but appearances and prior results can reveal identity',
                                '32x32 face outlines can be ambiguous; no calibrated visual reviewer',
                                'Gamma is a photometric stress test, not a simulation of prompt color edits']}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    cases = []
    for arm, batch in enumerate(images):
        for i in selected:
            cases.append(({'kind': 'edit', 'arm': arm, 'row': i}, batch[4*i], batch[4*i+2]))
    for j, i in enumerate(selected[:16]):
        original = images[j % 2][4*i]
        for kind in ('identity', 'gamma'):
            changed = original.clone() if kind == 'identity' else gamma_transform(original[None], .7)[0]
            cases.append(({'kind': kind, 'arm': j % 2, 'row': i}, original, changed))
    rng = random.Random(protocol['random_seed'])
    rng.shuffle(cases)
    key = []
    for page in range((len(cases) + 11) // 12):
        sheet = Image.new('RGB', (448, 6*128), 'white')
        draw = ImageDraw.Draw(sheet)
        for k, (record, first, second) in enumerate(cases[page*12:page*12+12]):
            ident = page*12+k+1
            x, y = (k % 2)*224, (k // 2)*128
            swap = rng.choice((False, True))
            for col, tensor in enumerate((second, first) if swap else (first, second)):
                pixels = ((tensor.clamp(-1, 1)+1)*127.5).round().byte().permute(1, 2, 0).numpy()
                sheet.paste(Image.fromarray(pixels).resize((96,96), Image.Resampling.NEAREST), (x+col*104,y+22))
            draw.text((x+4,y+4), f'Case {ident:03d}   A / B', fill='black')
            key.append({'case': ident, **record, 'swapped': swap})
        sheet.save(output / f'sheet-{page+1:02d}.png')
    (output / 'key.json').write_text(json.dumps(key, indent=2)+'\n')
    (output / 'ratings-template.json').write_text(json.dumps([{'case': r['case'], 'rating': '', 'note': ''} for r in key], indent=2)+'\n')
    torch.set_num_threads(4)
    probe = AttributeProbe().eval()
    probe.load_state_dict(torch.load(probe_path, map_location='cpu', weights_only=True)['model'])
    audit = []
    for report, batch in zip(reports, images):
        original = batch[::4]
        base = probe(original)[1].argmax(1)
        for gamma in (.7, 1., 1.3):
            changed = probe(gamma_transform(original, gamma))[1].argmax(1)
            audit.append({'checkpoint_sha256': report['checkpoint_sha256'], 'gamma': gamma,
                          'count': len(base), 'shape_prediction_change_rate': (changed != base).float().mean().item()})
    (output / 'photometric-audit.json').write_text(json.dumps({'results': audit, 'limitation': protocol['limitations'][-1]}, indent=2)+'\n')
    print(json.dumps({'cases': len(cases), 'sheets': (len(cases)+11)//12, 'photometric_audit': audit}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.control, args.candidate, args.probe, args.output)


if __name__ == '__main__':
    main()
