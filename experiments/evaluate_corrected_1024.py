"""Archive the final corrected1024 run and evaluate its frozen matched panels."""
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw
import torch

from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import read_attributes
from avatar_diffusion.evaluate_conditioning import alternate, choose_prompts
from avatar_diffusion.evaluate_quality import select_names
from avatar_diffusion.sample_conditional import load_reference_model as load_model, sample_prompt
from experiments.compare_selection import validate_configs, config_hash

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'data/runs/corrected-labels-1024-32000'
OUT = ROOT / 'checkpoints/conditional-corrected-labels-1024-32x32-step32000'
BASE = ROOT / 'checkpoints/conditional-corrected-labels-512-32x32-step32000'
PROTOCOL = ROOT / 'experiments/results/corrected-labels-1024-training-protocol.json'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(*args):
    subprocess.run([sys.executable, '-m', *map(str, args)], cwd=ROOT, check=True)


def pixels(tensor):
    return Image.fromarray(((tensor.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy())


def panel(folder, cases, samples, columns):
    """Keep all cases; record randomized columns before visual rating."""
    folder.mkdir(exist_ok=True)
    rng, key = random.Random(20261014), {}
    for start in range(0, len(cases), 4):
        sheet = Image.new('RGB', (880, 4 * 240), 'white')
        draw = ImageDraw.Draw(sheet)
        for row, case in enumerate(cases[start:start + 4]):
            index = start + row
            y = row * 240
            draw.text((8, y + 2), f"Case {index} seed {case['seed']}", fill='black')
            prompt = case['prompt']
            import textwrap
            draw.multiline_text((8, y + 16), '\n'.join(textwrap.wrap(prompt, 135)), fill='black', spacing=2)
            order = list(columns)
            rng.shuffle(order)
            key[str(index)] = dict(zip(('A', 'B'), order))
            for col, name in enumerate(order):
                draw.text((col * 440 + 8, y + 68), chr(65 + col), fill='black')
                sheet.paste(pixels(samples[name][index]).resize((144, 144), Image.Resampling.NEAREST), (col * 440 + 100, y + 86))
        sheet.save(folder / f'sheet-{start // 4 + 1:02d}.png')
    write(folder / 'cases.json', cases)
    write(folder / 'key.json', key)
    torch.save(samples, folder / 'samples.pt')


def main():
    torch.set_num_threads(4)
    p = read(PROTOCOL)
    for name, expected in p['source_sha256'].items():
        assert digest(ROOT / name) == expected
    assert digest(BASE / 'checkpoint.pt') == p['baseline_checkpoint_sha256']
    assert digest(RUN / 'experiment.json') == digest(PROTOCOL)
    for field, hash_field in (('selection', 'selection_sha256'), ('vocabulary', 'vocabulary_sha256')):
        assert digest(ROOT / p['training'][field]) == p['training'][hash_field]
    candidate = torch.load(RUN / 'checkpoint.pt', map_location='cpu', weights_only=True)
    baseline = torch.load(BASE / 'checkpoint.pt', map_location='cpu', weights_only=True)
    assert candidate['step'] == 32000 and candidate['examples_seen'] == 512000
    assert candidate['sampler'] == {'epoch': 500, 'next_batch': 0}
    assert candidate['batch_sizes'] == [16] * 32000
    assert len(candidate['loss_history']) == 32000
    assert torch.isfinite(torch.tensor(candidate['loss_history'])).all()
    assert all(torch.isfinite(t).all() for t in candidate['model'].values())
    validate_configs(baseline['config'], candidate['config'])
    assert set(baseline['training_images']) < set(candidate['training_images'])
    assert candidate['training_images'] == sorted(read(ROOT / p['training']['selection'])['images'])
    assert candidate['validation_images'] == baseline['validation_images']
    assert not set(candidate['training_images']) & set(candidate['validation_images'])
    assert torch.equal(candidate['rng']['training_generator'], baseline['rng']['training_generator'])
    OUT.mkdir(exist_ok=True)
    for source, name in ((RUN / 'checkpoint.pt', 'checkpoint.pt'), (RUN / 'config.json', 'config.json'),
                         (RUN / 'metrics.json', 'training-metrics.json'), (RUN / 'history.json', 'history.json'),
                         (RUN / 'vocab.json', 'vocab.json'), (RUN / 'sample-prompts.json', 'sample-prompts.json'),
                         (RUN / 'initial-state.json', 'initial-state.json'), (PROTOCOL, 'experiment.json'),
                         (ROOT / p['training']['selection'], 'selection.json'),
                         (RUN / 'samples/step-032000.png', 'validation-samples.png')):
        shutil.copy2(source, OUT / name)
    write(OUT / 'runtime.json', {'step': 32000, 'examples_seen': 512000, 'epochs': 500,
        'weights_and_losses_finite': True, 'source_hashes_verified': True,
        'baseline_config_difference_only_training_count_and_source': True,
        'same_final_training_noise_rng': True, 'same_validation_ids': True,
        'retains_baseline512': True, 'evaluation_script_sha256': digest(Path(__file__))})
    data = ROOT / 'data/raw/cartoonset10k'
    manifest = ROOT / 'data/prepared/manifest.json'
    model, vocab, _ = load_model(OUT / 'checkpoint.pt')
    control, cvocab, _ = load_model(BASE / 'checkpoint.pt')
    reference_quality = read(BASE / 'quality-metrics.json')
    assert reference_quality['checkpoint_sha256'] == digest(BASE / 'checkpoint.pt')
    assert reference_quality['evaluator_sha256'] == digest(ROOT / 'avatar_diffusion/evaluate_quality.py')
    names = select_names(read(manifest), 512, 31415)
    prompts = [caption_from_attributes(read_attributes((data / n).with_suffix('.csv'))) for n in names]
    assert names == reference_quality['prompt_ids'] and prompts == reference_quality['prompts']
    reference_semantic = read(BASE / 'conditioning-metrics.json')
    assert reference_semantic['checkpoint_sha256'] == digest(BASE / 'checkpoint.pt')
    assert reference_semantic['evaluator_sha256'] == digest(ROOT / 'avatar_diffusion/evaluate_conditioning.py')
    assert reference_semantic['training_config_sha256'] == config_hash(baseline['config'])
    attrs = [read_attributes((data / n).with_suffix('.csv')) for n in baseline['training_images']]
    pairs = {(a['face_color'], a['face_shape']) for a in attrs}
    selected = choose_prompts(read(manifest), data, 42, 16, 16, 'validation')
    assert [(r['image'], r['seed']) for r in reference_semantic['rows']] == [(n, s) for _, n in selected for s in range(8)]
    for row in reference_semantic['rows']:
        a = read_attributes((data / row['image']).with_suffix('.csv'))
        color = alternate(a['face_color'], 11, a['face_shape'], pairs, 'face_color')
        shape = alternate(a['face_shape'], 7, a['face_color'], pairs, 'face_shape')
        assert row['captions'] == [caption_from_attributes(a), caption_from_attributes(dict(a, face_color=color)), caption_from_attributes(dict(a, face_shape=shape))]
    qsample = sample_prompt(control, cvocab, prompts[0], 42000)
    assert torch.equal(((qsample + 1) * 127.5).round().byte(), torch.load(BASE / 'quality-samples.pt', weights_only=True)[0])
    ssample = sample_prompt(control, cvocab, reference_semantic['rows'][0]['captions'][0], 0)
    assert torch.equal(ssample, torch.load(BASE / 'conditioning-samples.pt', weights_only=True)[0])
    saved_control = OUT / 'control'; saved_control.mkdir(exist_ok=True)
    for source, name in (('quality-metrics.json', 'metrics.json'), ('quality-features.pt', 'features.pt')):
        shutil.copy2(BASE / source, saved_control / name)
    write(OUT / 'baseline-reuse.json', {'checkpoint_hash_verified': True, 'quality_prompt_texts_and_ids_verified': True,
        'semantic_prompt_texts_and_targets_verified': True, 'first_quality_and_semantic_samples_reproduced_exactly': True})
    quality = OUT / 'quality'
    if not (quality / 'metrics.json').exists():
        command('avatar_diffusion.evaluate_quality', '--checkpoint', OUT / 'checkpoint.pt',
                '--inception-weights', ROOT / 'data/cache/metrics/weights-inception-2015-12-05-6726825d.pth', '--output', quality)
    command('experiments.compare_quality', saved_control / 'metrics.json', quality / 'metrics.json', '--output', OUT / 'quality-comparison.json')
    semantic = OUT / 'conditioning'
    if not (semantic / 'metrics.json').exists():
        command('experiments.compare_selection', 'evaluate', '--control', BASE / 'checkpoint.pt',
                '--checkpoint', OUT / 'checkpoint.pt', '--probe', ROOT / 'checkpoints/conditional-full-32x32-step5000/attribute-probe.pt', '--output', semantic)
    command('experiments.compare_selection', 'compare', '--control', BASE / 'conditioning-metrics.json',
            '--candidate', semantic / 'metrics.json', '--control-config', BASE / 'config.json',
            '--candidate-config', OUT / 'config.json', '--output', OUT / 'semantic-comparison.json')
    short_cases = [dict(index=i * 4 + j, prompt=r['prompt'], requested=r['requested'], seed=s)
                   for i, r in enumerate(p['short_panel']['requests']) for j, s in enumerate(p['short_panel']['seeds'])]
    old_short = torch.load(BASE / 'short-review/samples.pt', weights_only=True)['candidate']
    assert read(BASE / 'short-review/cases.json') == short_cases
    new_short = torch.stack([sample_prompt(model, vocab, c['prompt'], c['seed']) for c in short_cases])
    panel(OUT / 'short-review', short_cases, {'control': old_short, 'candidate': new_short}, ('control', 'candidate'))
    visual = read(ROOT / 'experiments/results/demo-comparison-2026-10-14/comparison.json')
    cases = [dict(id=c['id'], category=c['category'], prompt=c['prompt'], seed=s) for c in visual['cases'] for s in visual['seeds']]
    old_samples = torch.load(ROOT / 'experiments/results/demo-comparison-2026-10-14/samples.pt', weights_only=True)['new']
    assert visual['models']['new']['sha256'] == digest(BASE / 'checkpoint.pt')
    new_samples = torch.stack([sample_prompt(model, vocab, c['prompt'], c['seed']) for c in cases])
    panel(OUT / 'prompt-review', cases, {'control': old_samples, 'candidate': new_samples}, ('control', 'candidate'))
    write(OUT / 'evaluation-status.json', {'quantitative_completed': True, 'visual_review_pending': True,
        'decision': 'Pending assistant visual review; demo unchanged', 'checkpoint_sha256': digest(OUT / 'checkpoint.pt')})
    print('Evaluation panels ready for visual review.', flush=True)


if __name__ == '__main__':
    main()
