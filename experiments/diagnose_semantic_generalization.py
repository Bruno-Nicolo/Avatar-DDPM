"""Compare geometric augmentation using only a disjoint split inside training."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision.transforms import v2, InterpolationMode

from avatar_diffusion.attribute_conditioning import SemanticProbe, FIELDS, LABELS
from avatar_diffusion.reproducibility import configure
from experiments.local_attribute_conditioning import measure, calibrate_batchnorm, write_json

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'data/runs/semantic-generalization-diagnosis'


def main():
    OUTPUT.mkdir(exist_ok=True)
    saved = torch.load(ROOT / 'data/runs/semantic-learning-diagnosis/train-pixels.pt', weights_only=True)
    images, targets = saved['images'], saved['targets']
    indices = torch.randperm(len(images), generator=torch.Generator().manual_seed(884))
    fit, held = indices[:2048], indices[2048:2560]
    report = {}
    for variant in ('baseline', 'flip', 'translation'):
        configure(314159, 4)
        model = SemanticProbe()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=.00003)
        transform = {'baseline': v2.Identity(), 'flip': v2.RandomHorizontalFlip(.5),
                     'translation': v2.RandomAffine(0, translate=(1/32, 1/32),
                                                    interpolation=InterpolationMode.BILINEAR, fill=1)}[variant]
        weights = {field: 1/torch.bincount(targets[fit,index][targets[fit,index]>=0],
                   minlength=len(LABELS[field])).float().clamp_min(1) for index,field in enumerate(FIELDS)}
        augmentation_rng = torch.Generator().manual_seed(9001)
        for epoch in range(60):
            model.train()
            order = fit[torch.randperm(len(fit), generator=torch.Generator().manual_seed(314159+epoch))]
            total = 0.
            for batch in order.split(128):
                # Keep augmentation randomness separate from model/Dropout randomness.
                model_rng = torch.get_rng_state()
                torch.set_rng_state(augmentation_rng.get_state())
                pixels = transform(images[batch])
                augmentation_rng.set_state(torch.get_rng_state())
                torch.set_rng_state(model_rng)
                logits = model(pixels)
                loss = sum(F.cross_entropy(logits[field], targets[batch,index], weight=weights[field], ignore_index=-1)
                           for index,field in enumerate(FIELDS))/len(FIELDS)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item()/16
            scheduler.step()
            if (epoch+1)%15==0:
                print(variant, epoch+1, round(total,4), flush=True)
        calibrate_batchnorm(model, images[fit], 128)
        report[variant]={'fit':measure(model, images[fit], targets[fit], 'cpu'),
                         'train_holdout':measure(model, images[held], targets[held], 'cpu')}
        write_json(OUTPUT/'ablation.json', report)
        print(variant, 'holdout', {field:round(s['accuracy']*100,1) for field,s in report[variant]['train_holdout'].items()}, flush=True)


if __name__=='__main__':
    main()
