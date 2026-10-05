"""Evaluate the frozen unconditional control beside both fixed conditional models."""

import copy
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.evaluate_shape_visual import _image
from avatar_diffusion.sample_conditional import load_model, sample_prompt
from avatar_diffusion.training_metrics import validation_loss


def verify_match(unconditional, conditional):
    """Check equal training budgets and settings, allowing only absence of text."""
    configs = [copy.deepcopy(item['config']) for item in (unconditional, conditional)]
    if 'text' in configs[0] or 'text' not in configs[1]:
        raise ValueError('Expected unconditional and conditional checkpoints')
    del configs[1]['text']
    # Conditional fingerprints include caption CSVs; each is verified separately below.
    for config in configs:
        del config['train_source_sha256'], config['validation_source_sha256']
    if configs[0] != configs[1]:
        raise ValueError('Training settings differ beyond text conditioning')
    for key in ('step', 'examples_seen', 'training_images', 'validation_images', 'sampler', 'batch_sizes'):
        if unconditional[key] != conditional[key]:
            raise ValueError(f'Training protocol differs: {key}')
    if not torch.equal(unconditional['rng']['training_generator'], conditional['rng']['training_generator']):
        raise ValueError('Training-noise consumption differs')
    if unconditional['step'] != 4000 or unconditional['examples_seen'] != 16000:
        raise ValueError('Use the predeclared final budget')


def render_comparisons(output, selection, samples, datasets):
    """Show every fixed seed, with source references only for conditional prompts."""
    for start in range(0, 16, 4):
        grid = Image.new('RGB', (4 * 104, 40 + 4 * 132), 'white')
        draw = ImageDraw.Draw(grid)
        for column, title in enumerate(('prompt source', 'attention', 'FiLM', 'unconditional')):
            draw.text((column * 104 + 3, 8), title, fill='black')
        for row, index in enumerate(range(start, start + 4)):
            item = selection[index]
            dataset = datasets[item['split']]
            source = dataset[dataset.names.index(item['image'])]
            top = 40 + row * 132
            draw.text((3, top), f"{item['split']} {index % 8}, shared noise seed {item['seed']}", fill='black')
            for column, image in enumerate((source, samples[1, index], samples[2, index], samples[0, index])):
                grid.paste(_image(image), (column * 104 + 3, top + 24))
        grid.save(output / f'comparison-seeds-{start:02d}-{start + 3:02d}.png')


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    output = Path(__file__).resolve().parent
    protocol = json.loads((output / 'protocol.json').read_text())
    conditional_dirs = [output.parent / name for name in (
        'conditional-64x64-128-pilot-step4000', 'conditional-64x64-128-film-step4000')]
    for directory, key in zip(conditional_dirs, ('control_checkpoint_sha256', 'film_checkpoint_sha256')):
        if hashlib.sha256((directory / 'checkpoint.pt').read_bytes()).hexdigest() != protocol[key]:
            raise ValueError('Frozen conditional checkpoint changed')
    if hashlib.sha256((output / 'manifest.json').read_bytes()).hexdigest() != protocol['manifest_sha256']:
        raise ValueError('Frozen manifest changed')
    saved = torch.load(output / 'checkpoint.pt', weights_only=True, map_location='cpu')
    config = saved['config']
    model = DDPM(UNet(config['base_channels'], config['image_size']), config['timesteps']).eval()
    model.load_state_dict(saved['model'])
    conditionals = [load_model(directory / 'checkpoint.pt') for directory in conditional_dirs]
    datasets = {split: AvatarDataset(output / 'manifest.json', Path('data/raw/cartoonset10k'), split)
                for split in ('train', 'validation')}
    for split, dataset in datasets.items():
        if dataset.fingerprint() != config[f'{split}_source_sha256']:
            raise ValueError('Unconditional source fingerprint differs')
    reference_rows = json.loads((conditional_dirs[0] / 'pilot-metrics.json').read_text())['rows']
    expected = [{'split': row['split'], 'image': row['image'], 'prompt': row['prompt'], 'seed': index}
                for index, row in enumerate(reference_rows)]
    if protocol['selection'] != expected or len(expected) != 16:
        raise ValueError('Fixed prompt and seed selection differs')
    noise_mse = {'unconditional': {split: validation_loss(model, data, 16, 10042, torch.device('cpu'))
                                  for split, data in datasets.items()}}
    for name, (conditional, vocabulary, snapshot) in zip(('attention', 'film'), conditionals):
        verify_match(saved, snapshot)
        encoded = {split: AvatarDataset(output / 'manifest.json', Path('data/raw/cartoonset10k'), split,
                                        vocabulary=vocabulary) for split in datasets}
        for split, dataset in encoded.items():
            if dataset.fingerprint() != snapshot['config'][f'{split}_source_sha256']:
                raise ValueError('Conditional image/caption fingerprint differs')
        noise_mse[name] = {split: validation_loss(conditional, data, 16, 10042, torch.device('cpu'))
                           for split, data in encoded.items()}
    samples = []
    for name, current in zip(('unconditional', 'attention', 'film'), [model] + [item[0] for item in conditionals]):
        generated = []
        for index, item in enumerate(expected):
            if name == 'unconditional':
                image = current.sample(1, torch.device('cpu'), torch.Generator().manual_seed(item['seed']))[0]
            else:
                vocabulary = conditionals[0 if name == 'attention' else 1][1]
                image = sample_prompt(current, vocabulary, item['prompt'], item['seed'])
            generated.append(image)
            if (index + 1) % 4 == 0:
                print(f'{name}: generated {index + 1}/16', flush=True)
        samples.append(torch.stack(generated))
    samples = torch.stack(samples)
    if samples.shape != (3, 16, 3, 64, 64) or not torch.isfinite(samples).all():
        raise ValueError('Expected all 48 finite fixed samples')
    torch.save(samples, output / 'samples.pt')
    render_comparisons(output, expected, samples, datasets)
    metrics = {'checkpoint_sha256': hashlib.sha256((output / 'checkpoint.pt').read_bytes()).hexdigest(),
               'model_order': ['unconditional', 'attention', 'film'], 'samples_per_model': 16,
               'fixed_corruption_noise_mse': noise_mse,
               'training_settings_and_noise_consumption_match': True,
               'semantic_accuracy_measured': False, 'quality_gate_applied': False}
    (output / 'evaluation-metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
