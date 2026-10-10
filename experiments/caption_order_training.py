"""Matched continuations with canonical or mixed complete-clause order."""

import argparse
import json
from pathlib import Path
import random
from unittest.mock import patch

import torch

from avatar_diffusion import train_unconditional
from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.sample_conditional import load_model, sample_prompt
from avatar_diffusion.training_metrics import prepare_batch
from experiments.caption_order import digest, paired_interval, reorder_caption

PROTOCOL = Path('experiments/results/caption-order-training-protocol.json')


def shuffle_batch(batch, vocabulary, seed, completed_steps):
    """Keep half of captions canonical; shuffle intact clauses with a step-local RNG."""
    images, ids, valid = batch
    rng = random.Random(seed + 100_000 + completed_steps)
    encoded = []
    for sequence, mask in zip(ids, valid):
        words = [vocabulary.tokens[index] for index in sequence[mask][1:-1].tolist()]
        caption = ' '.join(words).replace(' ,', ',').replace(' .', '.')
        if rng.random() >= .5:
            caption = reorder_caption(caption, 'shuffle', rng.randrange(2**63))
        encoded.append(vocabulary.encode(caption))
    return images, torch.stack([torch.from_numpy(p[0]) for p in encoded]), torch.stack(
        [torch.from_numpy(p[1]) for p in encoded])


def train(style, arguments):
    protocol = json.loads(PROTOCOL.read_text())
    for name, expected in protocol['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen training source differs: {name}')
    args = train_unconditional.build_parser().parse_args(arguments)
    if not args.conditional or not args.resume or args.steps != 18000:
        raise ValueError('Use conditional continuation from 16k to 18k')
    if digest(args.resume) != protocol['initial_checkpoint_sha256']:
        raise ValueError('Both arms must start from the frozen 16k checkpoint')
    if args.output.exists():
        raise ValueError('Use a new output directory')
    args.output.mkdir(parents=True)
    (args.output/'experiment.json').write_text(json.dumps({**protocol,'style':style,'arguments':arguments},indent=2)+'\n')
    if style == 'canonical':
        return train_unconditional.train(args)
    vocabulary = Vocabulary.load(args.vocab)
    step = 16000
    def prepare_shuffled(model,batch,device):
        nonlocal step
        changed = shuffle_batch(batch,vocabulary,args.seed,step)
        step += 1
        return prepare_batch(model,changed,device)
    with patch.object(train_unconditional,'prepare_batch',prepare_shuffled):
        return train_unconditional.train(args)


@torch.no_grad()
def robustness(checkpoint,evaluation,output):
    """Measure order-only pixel changes on the canonical paired evaluation panel."""
    if output.exists():
        raise ValueError('Use a new output directory')
    report = json.loads((evaluation/'metrics.json').read_text())
    if report['checkpoint_sha256'] != digest(checkpoint) or report['split'] != 'validation':
        raise ValueError('Use this checkpoint and its validation evaluation')
    rows = report['rows']
    if len(rows)!=128 or report['generation_seeds']!=list(range(8)):
        raise ValueError('Expected the frozen 16-prompt/eight-seed panel')
    source = torch.load(evaluation/'samples.pt',map_location='cpu',weights_only=True)
    torch.set_num_threads(4)
    model,vocabulary,_ = load_model(checkpoint)
    assert torch.equal(sample_prompt(model,vocabulary,rows[0]['captions'][0],rows[0]['seed']),source[0])
    records,images = [],[]
    for i,row in enumerate(rows):
        for mode in ('reverse','shuffle'):
            changed = sample_prompt(model,vocabulary,reorder_caption(row['captions'][0],mode),row['seed'])
            records.append({'image':row['image'],'seed':row['seed'],'mode':mode,
                            'original_caption':row['captions'][0],
                            'order_rmse':float(((source[4*i]-changed).square().mean()/4).sqrt()),
                            'seed_rmse':row['seed_change_rmse']})
            images.append(changed)
        if (i+1)%8==0:
            print(f'Robustness {i+1}/128',flush=True)
    output.mkdir(parents=True)
    torch.save(torch.stack(images),output/'samples.pt')
    result={'checkpoint_sha256':digest(checkpoint),'source_evaluation_sha256':digest(evaluation/'metrics.json'),
            'source_samples_sha256':digest(evaluation/'samples.pt'),'source_sampling_reproduced_exactly':True,
            'source_sha256':digest(Path(__file__)),'rows':records,
            'mean_order_rmse':sum(r['order_rmse'] for r in records)/len(records)}
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))


def compare_robustness(control,candidate):
    """Require a 25% reduction, a negative paired upper bound and both variants improving."""
    keys = lambda report: {(r['image'],r['seed'],r['mode']):r for r in report['rows']}
    a,b = keys(control),keys(candidate)
    expected = {(name,seed,mode) for name,_,_ in a for seed in range(8) for mode in ('reverse','shuffle')}
    if (a.keys()!=b.keys() or len(a)!=len(control['rows']) or len(b)!=len(candidate['rows'])
            or set(a)!=expected):
        raise ValueError('Order panels must match completely')
    if any(a[k]['original_caption']!=b[k]['original_caption'] for k in a):
        raise ValueError('Order comparisons require identical original captions')
    names=sorted({k[0] for k in a})
    deltas=[sum(b[k]['order_rmse']-a[k]['order_rmse'] for k in a if k[0]==name)/16 for name in names]
    interval=paired_interval(deltas)
    mean=lambda report:sum(r['order_rmse'] for r in report['rows'])/len(report['rows'])
    ratio=mean(candidate)/mean(control)
    modes={mode:sum(b[k]['order_rmse']-a[k]['order_rmse'] for k in a if k[2]==mode)/(len(a)/2)
           for mode in ('reverse','shuffle')}
    return {'control_mean_order_rmse':mean(control),'candidate_mean_order_rmse':mean(candidate),
            'ratio':ratio,'paired_95_interval':interval,'mode_differences':modes,
            'passed':ratio<=.75 and interval[1]<0 and all(v<0 for v in modes.values()),
            'limitation':'Stability is accepted only alongside semantic, quality and diversity gates'}


def main():
    import sys
    action=sys.argv[1]
    if action=='train':
        if sys.argv[2] not in ('canonical','mixed'):
            raise ValueError('Training style must be canonical or mixed')
        train(sys.argv[2],sys.argv[3:])
    elif action=='robustness':
        parser=argparse.ArgumentParser(description=__doc__)
        for name in ('checkpoint','evaluation','output'):
            parser.add_argument('--'+name,type=Path,required=True)
        args=parser.parse_args(sys.argv[2:])
        robustness(args.checkpoint,args.evaluation,args.output)
    else:
        raise ValueError('Use train or robustness')


if __name__=='__main__':
    main()
