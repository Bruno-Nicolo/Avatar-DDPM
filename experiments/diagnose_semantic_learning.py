"""Train-only controlled probes for the failed semantic classifier acquisition."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from avatar_diffusion.attribute_conditioning import FIELDS, LABELS
from avatar_diffusion.reproducibility import configure
from experiments.local_attribute_conditioning import load_data, targets_for, measure, write_json

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'data/runs/semantic-learning-diagnosis'


class UnnormalizedProbe(nn.Module):
    """Frozen failed architecture for this controlled diagnostic, not a checkpoint loader."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.GELU(), nn.AvgPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.AvgPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Flatten())
        self.heads = nn.ModuleDict({field: nn.Sequential(
            nn.Linear(4096, 64), nn.GELU(), nn.Dropout(.2), nn.Linear(64, len(LABELS[field]))) for field in FIELDS})

    def forward(self, images):
        hidden = self.features(images)
        return {field: head(hidden) for field, head in self.heads.items()}


def probe_for(variant):
    model = UnnormalizedProbe()
    if variant == 'batchnorm':
        layers = []
        for layer in model.features:
            layers.append(layer)
            if isinstance(layer, nn.Conv2d):
                layers.append(nn.BatchNorm2d(layer.out_channels))
        model.features = nn.Sequential(*layers)
    if variant == 'no_dropout':
        for head in model.heads.values():
            head[2] = nn.Identity()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', choices=('baseline', 'batchnorm'))
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    configure(42, 4)
    cache = OUTPUT / 'train-pixels.pt'
    if cache.exists():
        saved = torch.load(cache, weights_only=True)
        images, targets = saved['images'], saved['targets']
    else:
        protocol = json.loads((ROOT / 'experiments/results/local-attribute-conditioning-spatial-protocol.json').read_text())
        data, _ = load_data(protocol)
        data.cache_images()
        images, targets = data._cached_images, targets_for(data)
        torch.save({'images': images, 'targets': targets, 'names': data.names,
                    'fingerprint': protocol['train_fingerprint']}, cache)
    # All diagnostic fit and held-out examples belong to the original train split.
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(99))
    fit, held = order[:512], order[512:768]
    if args.check:
        model = probe_for(args.check)
        model.load_state_dict(torch.load(OUTPUT / (args.check+'.pt'), weights_only=True))
        scores = measure(model, images[fit], targets[fit], 'cpu')
        print({field: round(s['accuracy'], 4) for field,s in scores.items()}, flush=True)
        assert all(s['accuracy'] >= .94 for s in scores.values()), 'Failed to acquire all six train attributes'
        return
    report = {}
    for variant in ('baseline', 'batchnorm', 'higher_lr', 'no_dropout'):
        configure(314159, 4)
        model = probe_for(variant)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003 if variant == 'higher_lr' else .0003, weight_decay=.01)
        weights = {field: 1 / torch.bincount(targets[fit, index][targets[fit, index]>=0],
                   minlength=len(LABELS[field])).float().clamp_min(1) for index, field in enumerate(FIELDS)}
        start = time.monotonic()
        history = []
        for epoch in range(40):
            model.train()
            indices = fit[torch.randperm(len(fit), generator=torch.Generator().manual_seed(epoch + 314159))]
            total = 0.
            for batch in indices.split(64):
                logits = model(images[batch])
                loss = sum(F.cross_entropy(logits[field], targets[batch, index], weight=weights[field], ignore_index=-1)
                           for index, field in enumerate(FIELDS)) / len(FIELDS)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item()/8
            if (epoch+1) % 10 == 0:
                scores = measure(model, images[fit], targets[fit], 'cpu')
                row = {'epoch': epoch+1, 'loss': total, 'fit': {f: s['accuracy'] for f,s in scores.items()}}
                history.append(row)
                print(variant, json.dumps(row), flush=True)
        if variant == 'batchnorm':
            # Isolate learned features from accumulated running-statistic error.
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.reset_running_stats()
                    layer.momentum = None
            model.train()
            with torch.no_grad():
                for batch in images[fit].split(64):
                    model(batch)
        report[variant] = {'fit': measure(model, images[fit], targets[fit], 'cpu'),
                           'train_holdout': measure(model, images[held], targets[held], 'cpu'),
                           'history': history, 'seconds': time.monotonic()-start}
        write_json(OUTPUT / 'ablation.json', report)
        torch.save(model.state_dict(), OUTPUT / (variant+'.pt'))
        print(variant, 'complete', round(time.monotonic()-start,1), flush=True)


if __name__ == '__main__':
    main()
