"""Verify declared KID selections, input coverage and a deterministic diversity prompt."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch

from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import read_attributes
from avatar_diffusion.sample_conditional import load_model, sample_prompt

ARTIFACT = Path(__file__).resolve().parent
ROOT = ARTIFACT.parent.parent


def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    protocol = json.loads((ARTIFACT / 'protocol.json').read_text())
    assert hashlib.sha256((ARTIFACT / 'verify.py').read_bytes()).hexdigest() == protocol['verification_script_sha256']
    checkpoint = ROOT / protocol['checkpoint']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == protocol['checkpoint_sha256']
    assert hashlib.sha256((ARTIFACT / 'evaluate.py').read_bytes()).hexdigest() == protocol['evaluation_script_sha256']
    for name, digest in protocol['source_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    manifest_path = ROOT / protocol['manifest']
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == protocol['manifest_sha256']
    assert hashlib.sha256((checkpoint.parent / 'SHA256SUMS').read_bytes()).hexdigest() == protocol['model_artifact_sha256sums_sha256']
    for line in (checkpoint.parent / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256((checkpoint.parent / name).read_bytes()).hexdigest() == digest, name
    model, vocabulary, saved = load_model(checkpoint)
    assert saved['step'] == 5000 and vocabulary.max_length == 82
    manifest = json.loads(manifest_path.read_text())
    split_by_name = {row['image']: row['split'] for row in manifest['records']}
    coverage = Counter()
    for row in manifest['records']:
        if row['split'] not in ('test', 'compositional_ood'):
            continue
        attrs = read_attributes((ROOT / 'data/raw/cartoonset10k' / row['image']).with_suffix('.csv'))
        ids, mask = vocabulary.encode(caption_from_attributes(attrs))
        assert not (ids[mask] == vocabulary.token_to_id['<unk>']).any()
        coverage[row['split']] += 1
    assert dict(coverage) == protocol['input_coverage']['supported_full_caption_counts']
    historical = ROOT / 'checkpoints/conditional-quality-step5000'
    for split, label in (('test', 'test'), ('compositional_ood', 'ood')):
        result = json.loads((ARTIFACT / f'{split}-kid.json').read_text())
        selection = json.loads((ARTIFACT / f'{split}-selection.json').read_text())
        old = json.loads((historical / f'conditional-{label}-kid.json').read_text())
        assert result['records'] == selection['records'] == protocol['selection']['records'][split] == old['records']
        assert len(result['records']) == len({row['image'] for row in result['records']}) == 256
        assert all(split_by_name[row['image']] == split for row in result['records'])
        assert result['checkpoint_sha256'] == protocol['checkpoint_sha256']
        assert result['image_size'] == 64 and result['model_type'] == 'conditional'
        assert result['feature_extractor_weights_sha256'] == old['feature_extractor_weights_sha256'] == protocol['kid']['weights_sha256']
        for field in ('kid_subset_size', 'kid_subsets', 'torch_fidelity_version', 'feature_extractor'):
            assert result[field] == old[field], field
        assert result['kid_subsets'] == 50 and result['kid_subset_size'] == 100
        assert result['generated_images_this_run'] in (0, 256)
        assert math.isfinite(result['kid_mean']) and math.isfinite(result['kid_std'])
        if split == 'compositional_ood':
            counts = Counter()
            for row in result['records']:
                attrs = read_attributes((ROOT / 'data/raw/cartoonset10k' / row['image']).with_suffix('.csv'))
                counts[attrs['face_color'], attrs['face_shape']] += 1
            assert counts == Counter({tuple(pair): 128 for pair in manifest['split']['heldout_pairs']})
    diversity = json.loads((ARTIFACT / 'diversity/metrics.json').read_text())
    assert diversity['checkpoint_sha256'] == protocol['checkpoint_sha256']
    assert diversity['seeds'] == list(range(8)) and diversity['prompts'] == 16
    selected = protocol['selection']['records']['test'][:16]
    assert [row['image'] for row in diversity['rows']] == [row['image'] for row in selected]
    prompt = diversity['rows'][0]['prompt']
    samples = torch.stack([sample_prompt(model, vocabulary, prompt, seed) for seed in range(8)])
    distances = torch.pdist(((samples + 1) / 2).flatten(1)) / samples[0].numel() ** 0.5
    assert distances.mean().item() == diversity['rows'][0]['mean_pairwise_pixel_rmse']
    assert distances.min().item() == diversity['rows'][0]['min_pairwise_pixel_rmse']
    report = {'checkpoint_and_model_archive_unchanged': True, 'source_hashes_verified': True,
              'all_test_ood_captions_encode_without_unknown_tokens': True, 'caption_counts': dict(coverage),
              'both_kid_selections_match_historical32_exactly': True, 'ood_pairs_balanced_128_each': True,
              'feature_weights_and_kid_configuration_match_historical32': True,
              'diversity_prompt_order_and_seeds_verified': True, 'first_diversity_prompt_metrics_reproduced_exactly': True,
              'semantic_accuracy_measured': False, 'reused_kid_png_integrity_checked': False}
    (ARTIFACT / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
