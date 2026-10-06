"""Verify full-data training evidence and deterministic validation/prompt evaluation."""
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
    assert hashlib.sha256((ARTIFACT / 'evaluate-initial.py').read_bytes()).hexdigest() == protocol['evaluation_script_sha256']
    amendment = json.loads((ARTIFACT / 'evaluation-amendment.json').read_text())
    assert hashlib.sha256((ARTIFACT / 'evaluate.py').read_bytes()).hexdigest() == amendment['evaluation_script_sha256']
    assert hashlib.sha256((ARTIFACT / 'unsupported-prompts.json').read_bytes()).hexdigest() == amendment['unsupported_prompts_sha256']
    model, vocabulary, saved = load_model(ARTIFACT / 'checkpoint.pt')
    train = AvatarDataset(ARTIFACT / 'manifest.json', ROOT / 'data/raw/cartoonset10k', 'train', vocabulary=vocabulary)
    val = AvatarDataset(ARTIFACT / 'manifest.json', ROOT / 'data/raw/cartoonset10k', 'validation', vocabulary=vocabulary)
    assert train.names == saved['training_images'] and val.names == saved['validation_images']
    assert len(train) == 7757 and len(val) == 969
    assert saved['step'] == len(saved['loss_history']) == len(saved['batch_sizes']) == 1000
    assert all(math.isfinite(value) for value in saved['loss_history'])
    assert saved['config']['train_source_sha256'] == train.fingerprint()
    assert saved['config']['validation_source_sha256'] == val.fingerprint()
    sampler = EpochBatchSampler(len(train), 16, 42)
    sizes = []
    while len(sizes) < 1000:
        for indices in sampler:
            sizes.append(len(indices))
            sampler.advance()
            if len(sizes) == 1000:
                break
    assert saved['batch_sizes'] == sizes
    assert saved['sampler'] == sampler.state_dict()
    assert saved['examples_seen'] == sum(sizes)
    generator = torch.Generator().manual_seed(42)
    for size in sizes:
        torch.randint(100, (size,), generator=generator)
        torch.randn((size, 3, 64, 64), generator=generator)
    assert torch.equal(generator.get_state(), saved['rng']['training_generator'])
    caption = validation_caption_effect(model, val)
    assert caption == json.loads((ARTIFACT / 'caption-effect.json').read_text())
    assert abs(caption['correct_caption_noise_mse'] - saved['validations'][-1]['mse']) < 1e-6
    selection = json.loads((ARTIFACT / 'prompt-edits/selection.json').read_text())
    samples = torch.load(ARTIFACT / 'prompt-edits/samples.pt', weights_only=True)
    assert samples.shape == (8, 2, 3, 3, 64, 64)
    assert torch.isfinite(samples).all() and samples.min() >= -1 and samples.max() <= 1
    for seed in (0, 1):
        actual = sample_prompt(model, vocabulary, selection['cases'][0]['prompts']['original'], seed)
        assert torch.equal(actual, samples[0, seed, 0])
    targets = torch.stack([val[index][0] for index in range(8)])
    edits = json.loads((ARTIFACT / 'prompt-edits/metrics.json').read_text())
    assert noise_effect(model, vocabulary, selection['cases'], targets) == edits['noise_effect_on_eight_validation_targets']
    for split in ('test', 'compositional_ood'):
        result = json.loads((ARTIFACT / f'{split}-kid.json').read_text())
        declared = json.loads((ARTIFACT / f'{split}-selection.json').read_text())
        assert result['records'] == declared['records'] and len(result['records']) == 256
        allowed = {row['image'] for row in json.loads((ARTIFACT / 'manifest.json').read_text())['records'] if row['split'] == split}
        assert {row['image'] for row in result['records']} <= allowed
        assert len({row['image'] for row in result['records']}) == 256
        assert result['generated_images_this_run'] in (0, 256)
        assert math.isfinite(result['kid_mean']) and math.isfinite(result['kid_std'])
    result = {'source_code_unchanged': True, 'all_training_validation_ids_verified': True,
              'epoch_batch_sizes_and_cursor_verified': True, 'training_noise_rng_replay_exact': True,
              'caption_effect_reproduced_exactly': True, 'two_prompt_samples_reproduced_exactly': True,
              'edit_noise_metrics_reproduced_exactly': True, 'test_ood_selections_verified': True,
              'reused_kid_png_integrity_checked': False, 'examples_seen': saved['examples_seen'],
              'sampler': saved['sampler']}
    (ARTIFACT / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
