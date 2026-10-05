"""Check native DDPM sampling against independent Gaussian conditioning and an ideal denoiser."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from avatar_diffusion.ddpm import DDPM


def reference_posterior(betas):
    """Derive Gaussian posterior coefficients by adding prior and likelihood precisions."""
    betas = betas.double()
    alpha = 1 - betas
    cumulative = alpha.cumprod(0)
    clean, noisy, variance = [torch.zeros_like(betas) for _ in range(3)]
    clean[0] = 1
    for step in range(1, len(betas)):
        prior_variance = 1 - cumulative[step - 1]
        variance[step] = 1 / (1 / prior_variance + alpha[step] / betas[step])
        clean[step] = variance[step] * cumulative[step - 1].sqrt() / prior_variance
        noisy[step] = variance[step] * alpha[step].sqrt() / betas[step]
    return cumulative, clean, noisy, variance


class IdealDenoiser(nn.Module):
    """Return the exact epsilon implied by a known target and independently computed schedule."""

    def __init__(self, target, cumulative):
        super().__init__()
        self.image_size = target.shape[-1]
        self.register_buffer('target', target.double())
        self.register_buffer('cumulative', cumulative.double())

    def forward(self, image, timesteps):
        alpha = self.cumulative[timesteps, None, None, None]
        return ((image.double() - alpha.sqrt() * self.target) / (1 - alpha).sqrt()).to(image.dtype)


@torch.no_grad()
def verify(target, timesteps=100, seeds=range(16)):
    """Check every coefficient and native trajectory against a double-precision reference."""
    schedule = torch.linspace(1e-4 * 1000 / timesteps, 0.02 * 1000 / timesteps, timesteps)
    cumulative, clean, noisy, variance = reference_posterior(schedule)
    model = DDPM(IdealDenoiser(target, cumulative), timesteps).eval()
    coefficient_errors = {
        name: (getattr(model, name).double() - expected).abs().max().item()
        for name, expected in (('cumulative_alphas', cumulative), ('posterior_clean_coefficient', clean),
                               ('posterior_noisy_coefficient', noisy), ('posterior_variance', variance))
    }
    coefficient_tolerance, trajectory_tolerance = 2e-5, 5e-5
    rows, samples = [], []
    for seed in seeds:
        incoming = {}

        def capture(module, inputs):
            image, times = inputs
            incoming[int(times[0])] = image.detach().clone()

        handle = model.denoiser.register_forward_pre_hook(capture)
        generator = torch.Generator().manual_seed(seed)
        try:
            final = model.sample(1, torch.device('cpu'), generator)
        finally:
            handle.remove()
        if set(incoming) != set(range(timesteps)):
            raise AssertionError('Native sampler did not visit every step')
        reference_generator = torch.Generator().manual_seed(seed)
        reference = torch.randn(final.shape, generator=reference_generator)
        initial_equal = torch.equal(reference, incoming[timesteps - 1])
        reference = reference.double()
        errors = []
        for step in reversed(range(timesteps)):
            errors.append((incoming[step].double() - reference).abs().max().item())
            reference = clean[step] * target.double() + noisy[step] * reference
            if step:
                reference += variance[step].sqrt() * torch.randn(final.shape, generator=reference_generator).double()
        reference = reference.clamp(-1, 1)
        errors.append((final.double() - reference).abs().max().item())
        rng_equal = torch.equal(generator.get_state(), reference_generator.get_state())
        full_rmse = ((final[0] - target).square().mean() / 4).sqrt().item()
        rows.append({'seed': seed, 'initial_noise_exact': initial_equal, 'rng_consumption_exact': rng_equal,
                     'maximum_trajectory_absolute_error': max(errors),
                     'final_full_rgb_rmse': full_rmse,
                     'final_maximum_absolute_error': (final[0] - target).abs().max().item()})
        samples.append(final[0])
    passed = (max(coefficient_errors.values()) <= coefficient_tolerance
              and all(row['initial_noise_exact'] and row['rng_consumption_exact']
                      and row['maximum_trajectory_absolute_error'] <= trajectory_tolerance
                      and row['final_maximum_absolute_error'] <= trajectory_tolerance for row in rows))
    return {'timesteps': timesteps, 'coefficient_maximum_absolute_errors': coefficient_errors,
            'coefficient_tolerance': coefficient_tolerance, 'trajectory_tolerance': trajectory_tolerance,
            'rows': rows, 'passed': passed}, torch.stack(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Single-image diagnostic artifact directory')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    target = torch.load(args.source / 'diagnostic.pt', weights_only=True, map_location='cpu')['target']
    protocol = {'source_diagnostic_sha256': hashlib.sha256((args.source / 'diagnostic.pt').read_bytes()).hexdigest(),
                'source_checkpoint_sha256': hashlib.sha256((args.source / 'checkpoint.pt').read_bytes()).hexdigest(),
                'seeds': list(range(16)), 'timesteps': 100, 'updates_added': 0,
                'reference': 'Gaussian precision addition in float64; replay the same float32 Gaussian draws',
                'coefficient_tolerance': 2e-5, 'trajectory_tolerance': 5e-5}
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / 'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Output contains a different protocol')
    path.write_text(json.dumps(protocol, indent=2) + '\n')
    metrics, samples = verify(target, seeds=protocol['seeds'])
    torch.save(samples, args.output / 'samples.pt')
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2))
    if not metrics['passed']:
        raise AssertionError('Sampler verification failed')


if __name__ == '__main__':
    main()
