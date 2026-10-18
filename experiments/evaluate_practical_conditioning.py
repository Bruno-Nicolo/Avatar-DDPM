"""Compare existing demo and candidate against a separately declared practical target."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from avatar_diffusion.attribute_conditioning import SemanticProbe, LABELS, CLASS_IDS
from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import read_attributes, ATTRIBUTE_VARIANTS
from avatar_diffusion.reproducibility import configure
from avatar_diffusion.sample_conditional import load_model, load_reference_model, sample_prompt

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / 'data/runs/practical-conditioning-70'
PROTOCOL = ROOT / 'experiments/results/practical-conditioning-70-protocol.json'
FIELDS = ('face_color', 'face_shape', 'hair', 'hair_color', 'facial_hair', 'glasses')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def groups(field):
    """Keep ambiguous hair lengths as 'other', never force them into a requested class."""
    if field == 'hair':
        return tuple('absent' if s == 'a bald head' else 'long' if s.startswith('long ')
                     else 'short' if s.startswith('short ') or s in ('a close buzz cut', 'a receding hairline')
                     else 'other' for s in LABELS[field])
    if field in ('facial_hair', 'glasses'):
        absent = 'no facial hair' if field == 'facial_hair' else 'no glasses'
        return tuple('absent' if s == absent else 'present' for s in LABELS[field])
    return LABELS[field]


def category(attributes, field):
    return groups(field)[CLASS_IDS[field][attributes[field]]]


def predict(logits, field):
    """Sum fine-category probabilities before selecting a coarse category."""
    mapping = groups(field)
    categories = tuple(dict.fromkeys(mapping))
    probabilities = logits[field].softmax(-1)
    values = torch.stack([probabilities[..., [i for i, x in enumerate(mapping) if x == c]].sum(-1)
                          for c in categories], -1)
    return [categories[i] for i in values.argmax(-1).tolist()]


def prepare_cases(manifest, data_root, seeds, count, selection_seed):
    names = sorted(r['image'] for r in manifest['records'] if r['split'] == 'validation')
    names = random.Random(selection_seed).sample(names, len(names))
    # Hair-color cases need visible hair in the original and edited requests.
    names = [n for n in names if read_attributes((data_root / n).with_suffix('.csv'))['hair'] != 0][:count]
    forbidden = {tuple(pair) for pair in manifest['split']['heldout_pairs']}
    requests = []
    for index, name in enumerate(names):
        original = read_attributes((data_root / name).with_suffix('.csv'))
        edits = {}
        for field in FIELDS:
            choices = list(range(ATTRIBUTE_VARIANTS[field]))
            if field == 'hair':
                choices = [0, 18, 40]  # Explicit absent/short/long caption exemplars.
            elif field == 'facial_hair':
                choices = [14, 2]  # Absent/full beard; scored for presence only.
            elif field == 'glasses':
                choices = [11, 2]  # Absent/thin frames; scored for presence only.
            choices = choices[index % len(choices):] + choices[:index % len(choices)]
            for value in choices:
                edited = dict(original, **{field: value})
                if category(edited, field) == category(original, field):
                    continue
                if tuple(edited[f] for f in manifest['split']['heldout_attributes']) in forbidden:
                    continue
                edits[field] = dict(attributes=edited, prompt=caption_from_attributes(edited), target=category(edited, field))
                break
            if field not in edits:
                raise ValueError('No legal coarse edit: ' + field)
        requests.append(dict(index=index, image=name, attributes=original,
                             prompt=caption_from_attributes(original), seeds=seeds, edits=edits))
    return requests


def verify(protocol):
    for name, expected in protocol['sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError('Evaluation source or input changed: ' + name)


@torch.no_grad()
def evaluate(role, protocol, judge):
    loader = load_reference_model if role == 'demo' else load_model
    model, vocabulary, _ = loader(ROOT / protocol['checkpoints'][role])
    rows = []
    for request in protocol['requests']:
        path = RUN / role / f"case-{request['index']:02d}.pt"
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            if saved['protocol_sha256'] != digest(PROTOCOL) or saved['request'] != request:
                raise ValueError('Cached evaluation case provenance changed')
        else:
            prompts = [request['prompt']] + [request['edits'][f]['prompt'] for f in FIELDS]
            for prompt in prompts:
                if (vocabulary.encode(prompt)[0] == 1).any():
                    raise ValueError('Unknown token in an exact evaluation prompt')
            pixels = torch.stack([torch.stack([sample_prompt(model, vocabulary, p, seed) for p in prompts])
                                  for seed in request['seeds']])
            logits = judge(pixels.flatten(0, 1))
            predictions = {f: predict(logits, f) for f in FIELDS}
            saved = dict(protocol_sha256=digest(PROTOCOL), request=request, pixels=pixels, predictions=predictions)
            temporary = path.with_suffix('.tmp'); torch.save(saved, temporary); temporary.replace(path)
        for si, seed in enumerate(request['seeds']):
            before = {f: saved['predictions'][f][si * 7] for f in FIELDS}
            for fi, field in enumerate(FIELDS):
                after = {f: saved['predictions'][f][si * 7 + fi + 1] for f in FIELDS}
                target = request['edits'][field]['target']
                rows.append(dict(case=request['index'], image=request['image'], seed=seed, field=field,
                                 prompt=request['edits'][field]['prompt'], target=target, before=before, after=after,
                                 correct=after[field] == target,
                                 edit_success=after[field] == target and after[field] != before[field],
                                 preservation={f: after[f] == before[f] for f in FIELDS if f != field
                                               and not (field == 'hair' and target == 'absent' and f == 'hair_color')}))
        write(RUN / 'status.json', dict(stage='evaluating', role=role, completed_contexts=request['index'] + 1,
                                       total_contexts=len(protocol['requests']), demo_changed=False))
        print(role, request['index'] + 1, '/', len(protocol['requests']), flush=True)
    metrics = {}
    for field in FIELDS:
        selected = [r for r in rows if r['field'] == field]
        clusters = np.array([np.mean([r['correct'] for r in selected if r['case'] == q['index']]) for q in protocol['requests']])
        draws = np.random.default_rng(42).integers(0, len(clusters), (2000, len(clusters)))
        metrics[field] = dict(correct=sum(r['correct'] for r in selected), total=len(selected),
                              accuracy=float(clusters.mean()), prompt_cluster_95=np.quantile(clusters[draws].mean(1), [.025, .975]).tolist(),
                              edit_success=float(np.mean([r['edit_success'] for r in selected])),
                              by_target={c:dict(correct=sum(r['correct'] for r in selected if r['target'] == c),
                                                total=sum(r['target'] == c for r in selected)) for c in sorted({r['target'] for r in selected})})
    result = dict(role=role, metrics=metrics, rows=rows, all_six_at_least_70=all(m['accuracy'] >= .7 for m in metrics.values()),
                  mean_prediction_preservation=float(np.mean([v for r in rows for v in r['preservation'].values()])),
                  checkpoint_sha256=digest(ROOT / protocol['checkpoints'][role]), protocol_sha256=digest(PROTOCOL))
    write(RUN / role / 'metrics.json', result)
    return result


def render_review(protocol):
    """Show matched original/edit pairs with a concealed model assignment."""
    import secrets
    order = ['demo', 'candidate']; secrets.SystemRandom().shuffle(order)
    output = RUN / 'visual-review'; output.mkdir(exist_ok=False)
    visual_cases = []
    for field_index, field in enumerate(FIELDS):
        subset = protocol['requests'][::2]
        for start in (0, 8):
            canvas = Image.new('RGB', (460, 8 * 136 + 40), 'white'); draw = ImageDraw.Draw(canvas)
            draw.text((8, 5), field + ': A before / A edit / B before / B edit', fill='black')
            for row, request in enumerate(subset[start:start + 8]):
                visual_index = start + row; si = visual_index % len(request['seeds']); y = 40 + 136 * row
                item = dict(field=field, case=request['index'], seed=request['seeds'][si], target=request['edits'][field]['target'])
                visual_cases.append(item)
                draw.text((8, y), f"case{item['case']} seed{item['seed']} target: {item['target']}", fill='black')
                for column, role in enumerate(order):
                    pixels = torch.load(RUN / role / f"case-{request['index']:02d}.pt", weights_only=True)['pixels'][si]
                    for side, idx in enumerate((0, field_index + 1)):
                        array=((pixels[idx].clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()
                        canvas.paste(Image.fromarray(array).resize((104,104),Image.Resampling.NEAREST), (8+column*224+side*108, y+22))
            canvas.save(output / f'{field}-{start//8+1}.png')
    write(output / 'requests.json', dict(cases=visual_cases, uncertain_is_failure=True, threshold=.7,
                                        criterion='Requested edited attribute visibly matches the target; source prompt details in protocol. Preservation/quality recorded separately.'))
    write(output / 'column-key.json', dict(zip(('A','B'), order)))


def main():
    configure(42,4)
    protocol=json.loads(PROTOCOL.read_text()); verify(protocol)
    saved=torch.load(ROOT/protocol['judge'], map_location='cpu', weights_only=True)
    if saved['role']!='semantic_evaluation_judge' or saved['labels'] != LABELS:
        raise ValueError('Expected qualified evaluation judge')
    judge=SemanticProbe().eval();judge.load_state_dict(saved['model'])
    results={}
    for role in ('demo','candidate'):
        (RUN/role).mkdir(exist_ok=True); verify(protocol);results[role]=evaluate(role,protocol,judge)
    write(RUN/'comparison.json',dict(models={r:{k:v for k,v in x.items() if k!='rows'} for r,x in results.items()},
                                   visual_review='pending', demo_changed=False,
                                   limitation='Existing checkpoints differ in architecture, data and training budget. This is a practical selection evaluation, not a causal loss comparison. Reused validation, not a fresh held-out test.'))
    if not (RUN/'visual-review').exists():render_review(protocol)
    write(RUN/'status.json',dict(stage='automatic_complete_visual_pending',demo_changed=False))


if __name__=='__main__':main()
