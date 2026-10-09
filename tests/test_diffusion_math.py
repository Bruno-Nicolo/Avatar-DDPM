"""Check DDPM equations and the complete reverse chain against independent oracles."""

import unittest

import torch
from torch import nn

from avatar_diffusion.ddpm import DDPM


class DiffusionMathTests(unittest.TestCase):
    def test_forward_and_posterior_match_float64_equations(self):
        for count in (21, 25, 100, 1000):
            model = DDPM(nn.Identity(), count)
            beta = model.betas.double()
            alpha = 1 - beta
            cumulative = alpha.cumprod(0)
            previous = torch.cat((torch.ones(1, dtype=torch.float64), cumulative[:-1]))
            for actual, expected in (
                (model.cumulative_alphas, cumulative),
                (model.posterior_variance, beta * (1 - previous) / (1 - cumulative)),
                (model.posterior_clean_coefficient, beta * previous.sqrt() / (1 - cumulative)),
                (model.posterior_noisy_coefficient, alpha.sqrt() * (1 - previous) / (1 - cumulative)),
            ):
                # 1-alpha_bar at t=0 loses precision in float32 for 1,000 steps.
                tolerance = 2e-4 if count == 1000 else 3e-5
                torch.testing.assert_close(actual.double(), expected, rtol=tolerance, atol=1e-7)
            generator = torch.Generator().manual_seed(37)
            clean = torch.rand(3, 3, 32, 32, generator=generator) * 2 - 1
            noise = torch.randn(clean.shape, generator=generator)
            steps = torch.tensor([0, count // 2, count - 1])
            a = cumulative[steps, None, None, None]
            expected = a.sqrt() * clean.double() + (1 - a).sqrt() * noise.double()
            torch.testing.assert_close(model.noisy_image(clean, steps, noise).double(), expected,
                                       atol=5e-6, rtol=1e-5)
            self.assertEqual(model.posterior_variance[0].item(), 0)

    def test_entire_reverse_trace_and_rng_match_clean_image_oracle(self):
        generator = torch.Generator().manual_seed(42)
        reference = torch.Generator().manual_seed(42)
        clean = torch.linspace(-.7, .7, 3 * 32 * 32).reshape(1, 3, 32, 32)
        trace = []
        class Oracle(nn.Module):
            def forward(self, image, steps):
                trace.append((int(steps[0]), image.clone()))
                a = model.cumulative_alphas[steps, None, None, None]
                return (image - a.sqrt() * clean) / (1 - a).sqrt()
        model = DDPM(Oracle(), 100)
        generated = model.sample(1, torch.device('cpu'), generator)
        beta = model.betas.double()
        alpha = 1 - beta
        cumulative = alpha.cumprod(0)
        image = torch.randn(clean.shape, generator=reference).double()
        for (step, actual), expected_step in zip(trace, reversed(range(100))):
            self.assertEqual(step, expected_step)
            torch.testing.assert_close(actual.double(), image, atol=3e-4, rtol=3e-4)
            previous = cumulative[step - 1] if step else torch.tensor(1., dtype=torch.float64)
            mean = (beta[step] * previous.sqrt() * clean.double()
                    + alpha[step].sqrt() * (1 - previous) * image) / (1 - cumulative[step])
            variance = beta[step] * (1 - previous) / (1 - cumulative[step])
            image = mean
            if step:
                image += variance.sqrt() * torch.randn(clean.shape, generator=reference).double()
        self.assertEqual(len(trace), 100)
        self.assertTrue(torch.equal(generator.get_state(), reference.get_state()))
        torch.testing.assert_close(generated, clean, atol=1e-5, rtol=1e-5)
