"""Measure sensitivity to permutations of complete attribute clauses, without training."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.reference_model import ReferenceAttributeProbe as AttributeProbe
from avatar_diffusion.sample_conditional import load_reference_model as load_model, sample_prompt

PREFIX = 'a cartoon avatar with '


def reorder_caption(caption, mode, seed=20261010):
    """Move whole attribute phrases, preserving every word and punctuation token."""
    if not caption.startswith(PREFIX) or not caption.endswith('.'):
        raise ValueError('Expected a complete structured caption')
    parts = caption[len(PREFIX):-1].split(', ')
    if len(parts) != 18 or any(not part for part in parts):
        raise ValueError('Expected exactly 18 attribute clauses')
    if mode == 'reverse':
        order = list(reversed(parts))
    elif mode == 'shuffle':
        order = parts.copy()
        random.Random(seed).shuffle(order)
    else:
        raise ValueError('Unknown clause-order variant')
    assert Counter(parts) == Counter(order)
    return PREFIX + ', '.join(order) + '.'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_interval(values):
    """Bootstrap whole prompts, retaining every declared seed and permutation."""
    rng = random.Random(42)
    means = sorted(sum(values[rng.randrange(len(values))] for _ in values)/len(values)
                   for _ in range(2000))
    return [means[49], means[1949]]


@torch.no_grad()
def diagnose(checkpoint, evaluation, probe_path, output):
    if output.exists():
        raise ValueError('Use a new output directory')
    protocol_path = Path('experiments/results/caption-order-protocol.json')
    protocol = json.loads(protocol_path.read_text())
    for name, expected in protocol['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen source differs: {name}')
    report = json.loads((evaluation/'metrics.json').read_text())
    if report['checkpoint_sha256'] != digest(checkpoint) or report['checkpoint_sha256'] != protocol['checkpoint_sha256']:
        raise ValueError('Diagnostic checkpoint differs from source evaluation/protocol')
    if report['split'] != 'validation' or report['generation_seeds'] != list(range(8)):
        raise ValueError('Use the frozen validation panel and eight seeds')
    if digest(probe_path) != report['attribute_probe_sha256']:
        raise ValueError('Probe differs from evaluation')
    source = torch.load(evaluation/'samples.pt', map_location='cpu', weights_only=True)
    rows = report['rows']
    if len(rows) != 128 or source.shape != (512,3,32,32) or not torch.isfinite(source).all():
        raise ValueError('Expected 128 evaluated prompt/seed rows')
    keys = [(row['image'],row['seed']) for row in rows]
    if len(set(keys)) != 128 or len({key[0] for key in keys}) != 16:
        raise ValueError('Incomplete prompt/seed panel')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model, vocabulary, saved = load_model(checkpoint)
    probe = AttributeProbe().eval()
    probe.load_state_dict(torch.load(probe_path, map_location='cpu', weights_only=True)['model'])
    output.mkdir(parents=True)
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    # Check the saved source tensor against standard checkpoint sampling.
    assert torch.equal(sample_prompt(model,vocabulary,rows[0]['captions'][0],rows[0]['seed']),source[0])
    records, generated = [], []
    for i,row in enumerate(rows):
        original = source[4*i]
        base_color,base_shape = probe(original[None])
        for mode in ('reverse','shuffle'):
            prompt = reorder_caption(row['captions'][0],mode)
            encoded,valid = vocabulary.encode(prompt)
            assert 1 not in encoded[valid]  # No unknown tokens introduced.
            changed = sample_prompt(model,vocabulary,prompt,row['seed'])
            color,shape = probe(changed[None])
            records.append({'image':row['image'],'seed':row['seed'],'mode':mode,
                            'original_caption':row['captions'][0],'changed_caption':prompt,
                            'order_rmse':float(((original-changed).square().mean()/4).sqrt()),
                            'seed_rmse':row['seed_change_rmse'],
                            'color_prediction_changed':int(base_color.argmax(1))!=int(color.argmax(1)),
                            'shape_prediction_changed':int(base_shape.argmax(1))!=int(shape.argmax(1))})
            generated.append(changed)
        if (i+1)%8==0:
            print(f'Generated order variants for {i+1}/128 source rows',flush=True)
    samples = torch.stack(generated)
    torch.save(samples,output/'samples.pt')
    names = list(dict.fromkeys(row['image'] for row in rows))
    mean = lambda xs: sum(xs)/len(xs)
    deltas = [mean([r['order_rmse']-.5*r['seed_rmse'] for r in records if r['image']==name]) for name in names]
    interval = paired_interval(deltas)
    summary = {'checkpoint_sha256':digest(checkpoint),'protocol_sha256':digest(protocol_path),
               'source_evaluation_sha256':digest(evaluation/'metrics.json'),
               'source_samples_sha256':digest(evaluation/'samples.pt'),
               'source_sampling_reproduced_exactly':True,'prompts':16,'seeds':list(range(8)),
               'mean_order_rmse':mean([r['order_rmse'] for r in records]),
               'mean_seed_rmse':mean([r['seed_rmse'] for r in records]),
               'order_minus_half_seed_rmse_95_interval':interval,
               'numerical_gate_passed':interval[0]>0,
               'visual_gate': 'Pending review of all 32 prespecified seed-0/1 pairs; >=4 clear content changes required',
               'training_authorized_by_diagnostic':False,
               'by_mode':{mode:{'mean_order_rmse':mean([r['order_rmse'] for r in records if r['mode']==mode]),
                                'color_prediction_change_rate':mean([r['color_prediction_changed'] for r in records if r['mode']==mode]),
                                'shape_prediction_change_rate':mean([r['shape_prediction_changed'] for r in records if r['mode']==mode])}
                          for mode in ('reverse','shuffle')},
               'rows':records}
    picked=[i for i,row in enumerate(rows) if row['seed'] in (0,1)]
    assert len(picked)==32
    for page in range(4):
        sheet=Image.new('RGB',(336,8*126),'white')
        draw=ImageDraw.Draw(sheet)
        for local,i in enumerate(picked[page*8:page*8+8]):
            y=local*126
            draw.text((2,y+2),f"Case {page*8+local+1:02d} s{rows[i]['seed']} | original / reverse / shuffle",fill='black')
            for col,tensor in enumerate((source[4*i],samples[2*i],samples[2*i+1])):
                pixels=((tensor.clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()
                sheet.paste(Image.fromarray(pixels).resize((96,96),Image.Resampling.NEAREST),(col*112,y+22))
        sheet.save(output/f'sheet-{page+1}.png')
    (output/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--probe',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    diagnose(args.checkpoint,args.evaluation,args.probe,args.output)


if __name__=='__main__':
    main()
