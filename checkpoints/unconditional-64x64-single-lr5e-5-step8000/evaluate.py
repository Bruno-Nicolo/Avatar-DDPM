"""Compare single-target denoising with complete native unconditional reverse chains."""

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.data import load_normalized_image
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.evaluate_shape_visual import _image


def verify_match(saved, control):
    """Require unchanged training settings, preserved history and exactly 6,000 additional noise draws."""
    if saved['config'] != control['config'] or saved['config']['optimizer']['lr'] != 0.00005:
        raise ValueError('Continuation configuration differs')
    if control['step'] != 2000 or saved['step'] != 8000:
        raise ValueError('Require the fixed 2,000-to-8,000 continuation')
    for key in ('training_images', 'validation_images'):
        if saved[key] != control[key]:
            raise ValueError(f'Continuation source IDs differ: {key}')
    for key in ('loss_history', 'batch_sizes', 'logs', 'validations'):
        if saved[key][:len(control[key])] != control[key]:
            raise ValueError(f'Continuation changed saved history: {key}')
    generator = torch.Generator()
    generator.set_state(control['rng']['training_generator'])
    for _ in range(6000):
        torch.randint(100, (1,), generator=generator)
        torch.randn((1, 3, 64, 64), generator=generator)
    if not torch.equal(generator.get_state(), saved['rng']['training_generator']):
        raise ValueError('Continuation training-noise consumption differs')


def render_comparison(output, target, control, samples):
    """Display all sixteen paired endpoints under the same generation seeds."""
    sheet = Image.new('RGB', (8 * 104, 144 + 4 * 120), 'white')
    draw = ImageDraw.Draw(sheet)
    sheet.paste(_image(target), (4, 4))
    draw.text((4, 102), 'training target', fill='black')
    for seed in range(16):
        x, y = seed % 4 * 208, 144 + seed // 4 * 120
        for offset, (label, image) in enumerate((('step 2000', control[seed]), ('step 8000', samples[seed]))):
            sheet.paste(_image(image), (x + offset * 104 + 4, y))
            draw.text((x + offset * 104 + 4, y + 98), f's{seed} {label}', fill='black')
    sheet.save(output / 'comparison.png')


def distances(images, target, mask):
    """Measure aligned RGB RMSE per leading index, separately on the target foreground."""
    error = (images - target).square() / 4
    return {'full_rgb_rmse': error.mean((-3, -2, -1)).sqrt(),
            'foreground_rgb_rmse': error[..., mask].mean((-2, -1)).sqrt()}


def sample_with_trace(model, seed, steps):
    """Observe clipped x0 inside the unchanged production sampler; remove the hook on exit."""
    recorded = {}

    def capture(module, inputs, prediction):
        image, times = inputs[:2]
        step = int(times[0])
        if step in steps:
            alpha = model.cumulative_alphas[step]
            recorded[step] = ((image - (1 - alpha).sqrt() * prediction) / alpha.sqrt()).clamp(-1, 1)[0].clone()

    handle = model.denoiser.register_forward_hook(capture)
    try:
        final = model.sample(1, torch.device('cpu'), torch.Generator().manual_seed(seed))[0]
    finally:
        handle.remove()
    if set(recorded) != set(steps):
        raise ValueError('Native sampler did not visit every recorded level')
    return final, torch.stack([recorded[step] for step in steps])


def summarize_levels(images, target, mask, steps):
    """Retain every seed's reconstruction error and its mean at each observed level."""
    values = distances(images, target, mask)
    return [{'timestep': step, **{key: {'mean': tensor[:, index].mean().item(),
                                       'per_seed': tensor[:, index].tolist()}
                                  for key, tensor in values.items()}}
            for index, step in enumerate(steps)]


def render(output, tensors, protocol, metrics):
    """Show all final samples and every direct/native reconstruction at the fixed levels."""
    target, finals = tensors['target'], tensors['finals']
    grid = Image.new('RGB', (8 * 104, 148 + 2 * 124), 'white')
    draw = ImageDraw.Draw(grid)
    grid.paste(_image(target), (4, 4))
    draw.text((4, 102), 'training target', fill='black')
    for index, sample in enumerate(finals):
        x, y = index % 8 * 104 + 4, 148 + index // 8 * 124
        grid.paste(_image(sample), (x, y))
        row = metrics['samples'][index]
        draw.text((x, y + 98), f"s{index} {'pass' if row['accepted'] else 'fail'}", fill='black')
        draw.text((x, y + 110), f"FG {row['foreground_rgb_rmse']:.3f}", fill='black')
    grid.save(output / 'samples.png')
    for start in range(0, 16, 4):
        sheet = Image.new('RGB', (8 * 104, 24 + 8 * 120), 'white')
        draw = ImageDraw.Draw(sheet)
        for column, title in enumerate(['target'] + [f't={t}' for t in protocol['recorded_timesteps']]):
            draw.text((column * 104 + 4, 4), title, fill='black')
        for index in range(start, start + 4):
            for variant, key in enumerate(('direct_x0', 'native_x0')):
                y = 24 + ((index - start) * 2 + variant) * 120
                images = [target, *tensors[key][index]]
                for column, image in enumerate(images):
                    sheet.paste(_image(image), (column * 104 + 4, y))
                label = f'direct noise {protocol["direct_noise_seeds"][index]}' if variant == 0 else f'native seed {index}'
                draw.text((4, y + 98), label, fill='black')
        sheet.save(output / f'reconstruction-seeds-{start:02d}-{start + 3:02d}.png')


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    output = Path(__file__).resolve().parent
    protocol = json.loads((output / 'protocol.json').read_text())
    source = Path('data/raw/cartoonset10k') / protocol['training_image']
    for path, key in ((source, 'source_png_sha256'), (output / 'manifest.json', 'manifest_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol[key]:
            raise ValueError('Frozen source or manifest changed')
    saved = torch.load(output / 'checkpoint.pt', weights_only=True, map_location='cpu')
    control_dir = output.parent / 'unconditional-64x64-single-lr5e-5-step2000'
    for name, key in (('checkpoint.pt', 'control_checkpoint_sha256'),
                      ('diagnostic-metrics.json', 'control_metrics_sha256'),
                      ('diagnostic.pt', 'control_diagnostic_sha256'),
                      ('evaluate.py', 'control_evaluation_sha256')):
        if hashlib.sha256((control_dir / name).read_bytes()).hexdigest() != protocol[key]:
            raise ValueError('Frozen control changed')
    control = torch.load(control_dir / 'checkpoint.pt', weights_only=True, map_location='cpu')
    verify_match(saved, control)
    config = saved['config']
    expected = {'base_channels': 64, 'image_size': 64, 'timesteps': 100, 'seed': 42,
                'batch_size': 1, 'train_count': 1, 'validation_count': 32}
    if any(config[key] != value for key, value in expected.items()) or 'text' in config:
        raise ValueError('Single-image training configuration differs')
    if (saved['step'] != protocol['updates'] or saved['examples_seen'] != protocol['examples_seen']
            or saved['training_images'] != [protocol['training_image']]
            or saved['batch_sizes'] != [1] * 8000 or saved['sampler'] != {'epoch': 8000, 'next_batch': 0}):
        raise ValueError('Require the declared final single-image checkpoint')
    for split, limit in (('train', 1), ('validation', None)):
        dataset = AvatarDataset(output / 'manifest.json', source.parent, split, limit=limit)
        if dataset.fingerprint() != config[f'{split}_source_sha256']:
            raise ValueError('Selected source fingerprint differs')
    model = DDPM(UNet(64, 64), 100).eval()
    model.load_state_dict(saved['model'])
    target = torch.from_numpy(load_normalized_image(source, 64))
    mask = (target < 0.96).any(0)
    if not mask.any():
        raise ValueError('Target has no foreground')
    noise = torch.stack([torch.randn(target.shape, generator=torch.Generator().manual_seed(seed))
                         for seed in protocol['direct_noise_seeds']])
    steps = protocol['recorded_timesteps']
    direct, noise_errors = [], []
    for step in steps:
        times = torch.full((16,), step, dtype=torch.long)
        noisy = model.noisy_image(target.expand_as(noise), times, noise)
        prediction = model.predict(noisy, times)
        alpha = model.cumulative_alphas[step]
        direct.append(((noisy - (1 - alpha).sqrt() * prediction) / alpha.sqrt()).clamp(-1, 1))
        noise_errors.append((prediction - noise).square().mean((1, 2, 3)))
    direct = torch.stack(direct, dim=1)
    finals, native = [], []
    for seed in protocol['generation_seeds']:
        final, trace = sample_with_trace(model, seed, steps)
        finals.append(final)
        native.append(trace)
        print(f'traced {seed + 1}/16 native samples', flush=True)
    tensors = {'target': target, 'noise': noise, 'direct_x0': direct,
               'native_x0': torch.stack(native), 'finals': torch.stack(finals)}
    if any(not torch.isfinite(value).all() for value in tensors.values()):
        raise ValueError('Non-finite diagnostic tensor')
    errors = distances(tensors['finals'], target, mask)
    gate = protocol['reconstruction_gate']
    accepted = ((errors['full_rgb_rmse'] <= gate['maximum_full_rgb_rmse']) &
                (errors['foreground_rgb_rmse'] <= gate['maximum_foreground_rgb_rmse']))
    rows = [{'seed': seed, **{key: value[index].item() for key, value in errors.items()},
             'accepted': bool(accepted[index])}
            for index, seed in enumerate(protocol['generation_seeds'])]
    metrics = {'checkpoint_sha256': hashlib.sha256((output / 'checkpoint.pt').read_bytes()).hexdigest(),
               'foreground_pixels': int(mask.sum()), 'samples': rows,
               'accepted_total': int(accepted.sum()),
               'gate_passed': int(accepted.sum()) >= gate['required_accepted_samples'],
               'final_mean_rmse': {key: value.mean().item() for key, value in errors.items()},
               'direct_reconstruction': summarize_levels(direct, target, mask, steps),
               'native_reconstruction': summarize_levels(tensors['native_x0'], target, mask, steps),
               'direct_noise_mse': [{'timestep': step, 'mean': error.mean().item(), 'per_seed': error.tolist()}
                                    for step, error in zip(steps, noise_errors)],
               'semantic_accuracy_measured': False}
    torch.save(tensors, output / 'diagnostic.pt')
    (output / 'diagnostic-metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    render(output, tensors, protocol, metrics)
    control_tensors = torch.load(control_dir / 'diagnostic.pt', weights_only=True, map_location='cpu')
    if not torch.equal(control_tensors['noise'], noise) or not torch.equal(control_tensors['target'], target):
        raise ValueError('Direct evaluation target or noise differs')
    render_comparison(output, target, control_tensors['finals'], tensors['finals'])
    print(json.dumps({key: metrics[key] for key in ('accepted_total', 'gate_passed', 'final_mean_rmse')}, indent=2))


if __name__ == '__main__':
    main()
