"""Generate paired old/new demo samples for four explicit prompt categories."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

from avatar_diffusion.captions import tokenize
from avatar_diffusion.sample_conditional import load_reference_model as load_model, sample_prompt

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    'old': ('conditional-stratified-512-32x32-step32000',
            '3997d476594b600d645364e67b5e63ce67cb3c4cc403306a8249a5d8293b180e'),
    'new': ('conditional-corrected-labels-512-32x32-step32000',
            '433216c32198b7873a3a1b9b6bb7562c0ac8ba34d0c4dcb2161e5796b48098e0'),
}
SEEDS = (42, 7)


def prompts():
    """Keep controlled full-caption permutations and explicit OOV counterfactuals."""
    full = json.loads((ROOT / 'experiments/results/demo-long-prompts.json').read_text())['prompts']
    prefix = 'a cartoon avatar with '
    base = full[0]['prompt']
    clauses = base[len(prefix):-1].split(', ')
    assert len(clauses) == 18
    shuffled = clauses.copy()
    random.Random(20261014).shuffle(shuffled)
    front = [16, 13, 12] + [i for i in range(18) if i not in (16, 13, 12)]
    rows = [
        ('B01', 'brevi', 'Caso segnalato',
         'a cartoon avatar with a round face, with facial hair, long curly hair.',
         'Richiesta originale dell utente, senza riscritture.'),
        ('B02', 'brevi', 'Barba e ricci con parole di training',
         'a cartoon avatar with a round face, a full beard, long tight curls.',
         'Descrizione breve con espressioni presenti nelle descrizioni corrette.'),
        ('B03', 'brevi', 'Senza barba e capelli lisci',
         'a cartoon avatar with an oval face, no facial hair, long straight hair.',
         'Tre attributi; gli altri dettagli sono lasciati liberi.'),
        ('L01', 'lunghi', 'Descrizione completa - barba e ricci', full[0]['prompt'],
         'Tutti i 18 attributi nel loro ordine di training.'),
        ('L02', 'lunghi', 'Descrizione completa - senza barba', full[1]['prompt'],
         'Rispetto a L01 cambia soltanto la richiesta sulla barba.'),
        ('L03', 'lunghi', 'Descrizione completa - ricci corti', full[2]['prompt'],
         'Rispetto a L01 cambia soltanto la descrizione dei capelli.'),
        ('R01', 'riordinati', 'Ordine inverso', prefix + ', '.join(reversed(clauses)) + '.',
         'Stesse 18 frasi e stesse parole di L01; ordine inverso.'),
        ('R02', 'riordinati', 'Ordine mescolato', prefix + ', '.join(shuffled) + '.',
         'Stesse 18 frasi e stesse parole di L01; permutazione fissa.'),
        ('R03', 'riordinati', 'Capelli, barba e forma all inizio',
         prefix + ', '.join(clauses[i] for i in front) + '.',
         'Stesse 18 frasi di L01; capelli, barba e forma precedono gli altri attributi.'),
        ('V01', 'fuori_vocab', 'Una parola sconosciuta - freckles',
         'a cartoon avatar with a round face, a full beard, long tight curls, freckles.',
         'Rispetto a B02 aggiunge freckles. La parola viene convertita in <unk>.'),
        ('V02', 'fuori_vocab', 'Colore degli occhi sconosciuto - violet',
         base.replace('blue eyes', 'violet eyes'),
         'Rispetto a L01 sostituisce blue con violet; il resto e identico.'),
        ('V03', 'fuori_vocab', 'Parole presenti solo nel vecchio vocabolario',
         'a cartoon avatar with an oval face, light beard stubble, loose wavy hair.',
         'stubble e loose sono riconosciute dal vecchio modello e sconosciute al nuovo.'),
    ]
    for _, category, _, text, _ in rows:
        if category == 'riordinati':
            assert Counter(tokenize(text)) == Counter(tokenize(base))
            assert sorted(text[len(prefix):-1].split(', ')) == sorted(clauses)
    return [dict(id=i, category=c, title=t, prompt=p, note=n) for i, c, t, p, n in rows]


def generate(output):
    """Use exact prompt strings and the same CPU noise seed for both checkpoints."""
    if output.exists():
        raise ValueError('Use a fresh output directory')
    output.mkdir(parents=True)
    (output / 'images').mkdir()
    torch.set_num_threads(4)
    cases, provenance, tensors = prompts(), {}, {}
    for model_name, (folder, expected_hash) in MODELS.items():
        checkpoint = ROOT / 'checkpoints' / folder / 'checkpoint.pt'
        actual_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        assert actual_hash == expected_hash
        model, vocabulary, snapshot = load_model(checkpoint)
        provenance[model_name] = dict(checkpoint=str(checkpoint.relative_to(ROOT)),
                                      sha256=actual_hash, steps=snapshot['step'],
                                      vocabulary_size=len(vocabulary.tokens),
                                      token_capacity=vocabulary.max_length)
        samples = []
        for case in cases:
            ids, valid = vocabulary.encode(case['prompt'])
            unknown = list(dict.fromkeys(word for word in tokenize(case['prompt'])
                                        if word not in vocabulary.token_to_id))
            assert int(((ids == 1) & valid).sum()) == sum(
                word not in vocabulary.token_to_id for word in tokenize(case['prompt']))
            if case['category'] != 'fuori_vocab':
                assert not unknown
            case.setdefault('tokenization', {})[model_name] = dict(
                tokens=int(valid.sum()), capacity=vocabulary.max_length, unknown_words=unknown)
            for seed in SEEDS:
                image = sample_prompt(model, vocabulary, case['prompt'], seed)
                assert torch.isfinite(image).all()
                samples.append(image)
                pixels = ((image.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
                filename = f'images/{case["id"]}-seed{seed}-{model_name}.png'
                Image.fromarray(pixels).save(output / filename)
                case.setdefault('images', {}).setdefault(str(seed), {})[model_name] = filename
                if case['id'] == 'B01' and seed == 42:
                    if model_name == 'old':
                        expected = np.array(Image.open(ROOT / 'experiments/results/demo-prompt-regression/current.png'))
                    else:
                        reference = torch.load(checkpoint.parent / 'short-review/samples.pt', weights_only=True)['candidate'][3]
                        expected = ((reference + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
                    assert np.array_equal(pixels, expected)
        tensors[model_name] = torch.stack(samples)
        print(f'Generated {len(samples)} samples: {model_name}', flush=True)
    assert all(c['tokenization']['old']['unknown_words'] and c['tokenization']['new']['unknown_words']
               for c in cases if c['id'] in ('V01', 'V02'))
    assert cases[-1]['tokenization']['old']['unknown_words'] == []
    assert cases[-1]['tokenization']['new']['unknown_words'] == ['stubble', 'loose']
    torch.save(tensors, output / 'samples.pt')
    report = dict(models=provenance, seeds=list(SEEDS), native_resolution=[32, 32],
                  left_model='old', right_model='new', cases=cases,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  note='All cases and seeds retained. No inference prompt rewriting. OOV words map to <unk>.')
    (output / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')
    print(output / 'comparison.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'experiments/results/demo-comparison-2026-10-14')
    generate(parser.parse_args().output)
