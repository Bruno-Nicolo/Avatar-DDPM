"""Compare full-caption continuation with targeted short-caption supervision."""

import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import torch

from avatar_diffusion import train_unconditional
from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.training_metrics import prepare_batch
from experiments.compare_selection import digest

PROTOCOL = Path('experiments/results/short-prompt-protocol.json')
PREFIX = 'a cartoon avatar with '
FIELDS = tuple(ATTRIBUTE_VARIANTS)


def training_caption(caption, rng):
    """Keep complete descriptions or describe only face shape, facial hair and hair."""
    if not caption.startswith(PREFIX) or not caption.endswith('.'):
        raise ValueError('Expected a complete structured training caption')
    clauses = caption[len(PREFIX):-1].split(', ')
    if len(clauses) != len(FIELDS):
        raise ValueError('Expected all 18 training attributes')
    if rng.random() < .5:
        return caption
    shape, beard, hair = (clauses[FIELDS.index(field)]
                          for field in ('face_shape', 'facial_hair', 'hair'))
    if beard != 'no facial hair' and rng.random() < .5:
        beard = 'with facial hair'
    if hair == 'long tight curls' and rng.random() < .5:
        hair = 'long curly hair'
    return PREFIX + ', '.join((shape, beard, hair)) + '.'


def short_batch(batch, vocabulary, seed, completed_steps):
    """Use a local step-based RNG; preserve image, optimizer and diffusion randomness."""
    images, ids, valid = batch
    rng = random.Random(seed + 100_000 + completed_steps)
    encoded = []
    for sequence, mask in zip(ids, valid):
        words = [vocabulary.tokens[i] for i in sequence[mask][1:-1].tolist()]
        caption = ' '.join(words).replace(' ,', ',').replace(' .', '.')
        encoded.append(vocabulary.encode(training_caption(caption, rng)))
    return images, torch.stack([torch.from_numpy(p[0]) for p in encoded]), torch.stack(
        [torch.from_numpy(p[1]) for p in encoded])


def train(style, arguments):
    """Run either frozen arm from the identical 32k checkpoint with the same budget."""
    protocol = json.loads(PROTOCOL.read_text())
    for name, expected in protocol['source_sha256'].items():
        if digest(Path(name)) != expected:
            raise ValueError(f'Frozen source differs: {name}')
    args = train_unconditional.build_parser().parse_args(arguments)
    if style not in ('full', 'short'):
        raise ValueError('Use full or short')
    if not args.conditional or not args.resume or args.steps != protocol['final_step']:
        raise ValueError('Use the frozen conditional continuation budget')
    if digest(args.resume) != protocol['initial_checkpoint_sha256']:
        raise ValueError('Both arms must start from the frozen checkpoint')
    if args.output.exists():
        raise ValueError('Use a new output directory')
    args.output.mkdir(parents=True)
    (args.output / 'experiment.json').write_text(json.dumps(
        {**protocol, 'style': style, 'arguments': arguments}, indent=2) + '\n')
    if style == 'full':
        return train_unconditional.train(args)
    vocabulary = Vocabulary.load(args.vocab)
    step = protocol['initial_step']

    def prepare_short(model, batch, device):
        nonlocal step
        changed = short_batch(batch, vocabulary, args.seed, step)
        step += 1
        return prepare_batch(model, changed, device)

    with patch.object(train_unconditional, 'prepare_batch', prepare_short):
        return train_unconditional.train(args)


if __name__ == '__main__':
    train(sys.argv[1], sys.argv[2:])
