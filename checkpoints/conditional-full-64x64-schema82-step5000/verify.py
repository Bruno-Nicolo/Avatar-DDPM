"""Verify source/configuration, full-data accounting and deterministic validation evidence."""
import hashlib
import json
import math
from pathlib import Path

import torch

from avatar_diffusion.dataset import AvatarDataset, EpochBatchSampler
from avatar_diffusion.evaluate_conditioning import validation_caption_effect
from avatar_diffusion.evaluate_prompt_edits import noise_effect
from avatar_diffusion.sample_conditional import load_model, sample_prompt

ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parent.parent


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads((ARTIFACT / 'protocol.json').read_text())
    for name, digest in protocol['source_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    for name in ('evaluate.py', 'verify.py', 'compare.py'):
        assert hashlib.sha256((ARTIFACT / name).read_bytes()).hexdigest() == protocol['evaluation_source_sha256'][name]
    start = ROOT / protocol['starting_directory']
    for name, digest in protocol['starting_artifact_sha256'].items():
        assert hashlib.sha256((start / name).read_bytes()).hexdigest() == digest, name
    initial = torch.load(start / 'checkpoint.pt', map_location='cpu', weights_only=True)
    model, vocabulary, saved = load_model(ARTIFACT / 'checkpoint.pt')
    config = saved['config']
    assert config == initial['config']
    for key in ('training_images', 'validation_images'):
        assert saved[key] == initial[key]
    for key in ('loss_history', 'batch_sizes', 'logs', 'validations'):
        assert saved[key][:len(initial[key])] == initial[key], key
    assert saved['step'] == 5000 and vocabulary.max_length == 82
    for field in ('base_channels', 'batch_size', 'timesteps', 'seed', 'device'):
        assert config[field] == protocol['training'][field]
    assert config['optimizer']['lr'] == 0.0002 and config['image_size'] == 64
    assert config['text']['conditioning'] == 'cross_attention_16x16'
    train = AvatarDataset(ARTIFACT / 'manifest.json', ROOT / 'data/raw/cartoonset10k', 'train', vocabulary=vocabulary)
    val = AvatarDataset(ARTIFACT / 'manifest.json', ROOT / 'data/raw/cartoonset10k', 'validation', vocabulary=vocabulary)
    assert train.names == saved['training_images'] and val.names == saved['validation_images']
    assert len(train) == 7757 and len(val) == 969
    assert config['train_source_sha256'] == train.fingerprint()
    assert config['validation_source_sha256'] == val.fingerprint()
    assert config['manifest_sha256'] == protocol['manifest_sha256']
    assert hashlib.sha256((ARTIFACT / 'vocab.json').read_bytes()).hexdigest() == protocol['vocab_sha256']
    assert len(saved['loss_history']) == len(saved['batch_sizes']) == 5000
    assert all(math.isfinite(loss) for loss in saved['loss_history'])
    sampler = EpochBatchSampler(len(train), 16, 42)
    sizes = []
    while len(sizes) < 5000:
        for batch in sampler:
            sizes.append(len(batch)); sampler.advance()
            if len(sizes) == 5000:
                break
    assert sizes == saved['batch_sizes'] and sum(sizes) == saved['examples_seen']
    assert sampler.state_dict() == saved['sampler']
    generator = torch.Generator().manual_seed(42)
    for size in sizes:
        torch.randint(100, (size,), generator=generator)
        torch.randn((size, 3, 64, 64), generator=generator)
    assert torch.equal(generator.get_state(), saved['rng']['training_generator'])
    previous_model, _, _ = load_model(start / 'checkpoint.pt')
    previous_model.train()
    restored_sampler = EpochBatchSampler(len(train), 16, 42)
    restored_sampler.load_state_dict(initial['sampler'])
    indices = next(iter(restored_sampler))
    batch = [train[index] for index in indices]
    clean, ids, valid = (torch.stack([item[field] for item in batch]) for field in range(3))
    resumed_generator = torch.Generator()
    resumed_generator.set_state(initial['rng']['training_generator'])
    times = torch.randint(100, (len(clean),), generator=resumed_generator)
    noise = torch.randn(clean.shape, generator=resumed_generator)
    with torch.no_grad():
        first_loss = previous_model.loss(clean, times, noise, previous_model.denoiser.encode_text(ids, valid)).item()
    assert first_loss == saved['loss_history'][2000]
    del previous_model
    caption = validation_caption_effect(model, val)
    assert caption == json.loads((ARTIFACT / 'caption-effect.json').read_text())
    assert abs(caption['correct_caption_noise_mse'] - saved['validations'][-1]['mse']) < 1e-6
    assert [row['step'] for row in saved['validations']] == list(range(0, 5001, 500))
    selection = json.loads((ARTIFACT / 'prompt-edits/selection.json').read_text())
    assert [row['image'] for row in selection['cases']] == val.names[:8]
    samples = torch.load(ARTIFACT / 'prompt-edits/samples.pt', weights_only=True)
    assert samples.shape == (8, 2, 3, 3, 64, 64) and torch.isfinite(samples).all()
    assert samples.min() >= -1 and samples.max() <= 1
    for seed in (0, 1):
        assert torch.equal(sample_prompt(model, vocabulary, selection['cases'][0]['prompts']['original'], seed), samples[0, seed, 0])
    targets = torch.stack([val[index][0] for index in range(8)])
    edits = json.loads((ARTIFACT / 'prompt-edits/metrics.json').read_text())
    assert noise_effect(model, vocabulary, selection['cases'], targets) == edits['noise_effect_on_eight_validation_targets']
    assert sum(p.numel() for p in model.parameters()) == 1287107
    result = {'source_and_config_verified': True, 'full_data_ids_and_fingerprints_verified': True,
              'epoch_batch_sizes_and_cursor_verified': True, 'training_rng_replay_exact': True, 'starting_archive_unchanged': True,
              'initial_config_and_history_prefix_preserved': True, 'first_resumed_loss_reproduced_exactly': True,
              'caption_effect_reproduced_exactly': True, 'two_prompt_samples_reproduced_exactly': True,
              'edit_noise_metrics_reproduced_exactly': True, 'all_scheduled_validation_steps_verified': True,
              'test_ood_generation_performed': False, 'examples_seen': saved['examples_seen'], 'sampler': saved['sampler']}
    (ARTIFACT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
