"""Audit real validation pairs, text gradients and train/inference agreement.

This diagnostic never updates or saves model weights. Noise and prompt IDs are
fixed, and no test/OOD source metadata is opened.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random

import torch

from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.sample_conditional import load_reference_model as load_model
from avatar_diffusion.training_metrics import prepare_batch


def audit(checkpoint, manifest, data_root):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model, vocabulary, saved = load_model(checkpoint)
    assert saved['config']['manifest_sha256'] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    if len(model.betas) != 100:
        raise ValueError('This audit uses the current 100-step conditional protocol')
    population = AvatarDataset(manifest, data_root, 'validation', vocabulary=vocabulary)
    names = random.Random(42).sample(population.names, 16)
    indices = [population.names.index(name) for name in names]
    items = [population[index] for index in indices]
    batch = tuple(torch.stack(values) for values in zip(*items))
    for index, name in zip(indices, names):
        attributes = read_attributes((data_root / name).with_suffix('.csv'))
        expected = vocabulary.encode(caption_from_attributes(attributes))
        assert all(torch.equal(actual, torch.from_numpy(encoded))
                   for actual, encoded in zip(population.encoded[index], expected))
    assert not (set(saved['training_images']) & set(population.names))
    vocab = Vocabulary(tuple(saved['config']['text']['tokens']), vocabulary.max_length)
    train = AvatarDataset(manifest, data_root, 'train', vocabulary=vocab, selection=saved['training_images'])
    assert train.fingerprint() == saved['config']['train_source_sha256']
    unknowns = sum(int((ids == 1).sum()) for ids, valid in train.encoded)
    assert unknowns == 0
    observed_length = max(int(valid.sum()) for ids, valid in train.encoded)
    assert observed_length <= vocabulary.max_length
    clean, context = prepare_batch(model, batch, torch.device('cpu'))
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(10042))
    diagnostics = []
    with torch.no_grad():
        for step in (0, 10, 30, 50, 70, 99):
            timesteps = torch.full((len(clean),), step, dtype=torch.long)
            noisy = model.noisy_image(clean, timesteps, noise)
            actual = model.predict(noisy, timesteps, context)
            shuffled = model.predict(noisy, timesteps, (context[0].roll(1, 0), context[1].roll(1, 0)))
            diagnostics.append({'step': step, 'correct_caption_noise_mse': (actual-noise).square().mean().item(),
                                'shuffled_caption_noise_mse': (shuffled-noise).square().mean().item(),
                                'prediction_change_rmse': (actual-shuffled).square().mean().sqrt().item()})
    model.train()
    steps = torch.full((len(clean),), 50, dtype=torch.long)
    clean, context = prepare_batch(model, batch, torch.device('cpu'))
    prediction = model.predict(model.noisy_image(clean, steps, noise), steps, context)
    loss = (prediction-noise).square().mean()
    loss.backward()
    norms = {}
    for name, parameter in model.denoiser.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        if name.startswith(('text_encoder.', 'cross_attention.', 'query_norm.')):
            norms[name] = parameter.grad.norm().item()
            assert norms[name] > 0, name
    assert torch.equal(model.denoiser.text_encoder.tokens.weight.grad[0], torch.zeros(64))
    model.eval()
    with torch.no_grad():
        clean, context = prepare_batch(model, batch, torch.device('cpu'))
        inferred = model.predict(model.noisy_image(clean, steps, noise), steps, context)
    torch.testing.assert_close(prediction, inferred, rtol=1e-4, atol=1e-5)
    return {'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'checkpoint_step': saved['step'], 'training_count': len(train), 'validation_ids': names,
            'training_sources_match': True, 'train_validation_disjoint': True, 'train_unknown_tokens': unknowns,
            'prompt_capacity': vocabulary.max_length, 'max_observed_training_tokens': observed_length,
            'text_gradient_norms': norms,
            'padding_embedding_gradient_zero': True,
            'train_inference_max_difference': (prediction-inferred).abs().max().item(),
            'caption_diagnostics': diagnostics,
            'scope': 'Real validation pairs and training-source fingerprints; no weight update, no test/OOD metadata',
            'limitation': 'Gradient flow and prompt sensitivity do not establish semantic generation quality'}


def audit_pixels(checkpoints, manifest_path, data_root):
    """Detect identical processed pixels across actual training subsets and validation."""
    training = set()
    for checkpoint in checkpoints:
        training.update(torch.load(checkpoint, map_location='cpu', weights_only=True)['training_images'])
    manifest = json.loads(manifest_path.read_text())
    validation = {row['image'] for row in manifest['records'] if row['split'] == 'validation'}
    groups = defaultdict(list)
    for name in sorted(training | validation):
        pixels = load_normalized_image(data_root / name)
        groups[hashlib.sha256(pixels.tobytes()).hexdigest()].append(name)
    duplicates = [names for names in groups.values() if len(names) > 1]
    leakage = [names for names in duplicates if set(names) & training and set(names) & validation]
    assert not leakage, leakage
    return {'selected_training_union': len(training), 'validation_count': len(validation),
            'normalized_pixel_duplicate_groups': duplicates, 'cross_split_duplicate_groups': leakage,
            'scope': 'Actual training subsets and validation; no test/OOD source files'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, action='append', required=True)
    parser.add_argument('--manifest', type=Path, default=Path('data/prepared/manifest.json'))
    parser.add_argument('--data-root', type=Path, default=Path('data/raw/cartoonset10k'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {'auditor_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'models': [audit(path, args.manifest, args.data_root) for path in args.checkpoint],
              'processed_pixel_audit': audit_pixels(args.checkpoint, args.manifest, args.data_root)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
