"""Check velocity/noise conversion at both extremes of the actual schedule."""

import unittest

import torch
from torch import nn

from experiments.velocity_ablation import VelocityDDPM


class FixedPrediction(nn.Module):
    def __init__(self, velocity):
        super().__init__()
        self.velocity = nn.Parameter(velocity.clone())

    def forward(self, image, timesteps):
        return self.velocity


class VelocityAblationTests(unittest.TestCase):
    def test_perfect_velocity_has_zero_loss_and_recovers_noise_and_clean(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        clean = torch.rand(2, 3, 32, 32) * 2 - 1
        noise = torch.randn_like(clean)
        steps = torch.tensor([0, 99])
        model = VelocityDDPM(FixedPrediction(torch.zeros_like(clean)))
        cumulative = model.cumulative_alphas[steps, None, None, None]
        velocity = cumulative.sqrt() * noise - (1 - cumulative).sqrt() * clean
        model.denoiser.velocity.data.copy_(velocity)
        self.assertEqual(model.loss(clean, steps, noise).item(), 0)
        noisy = model.noisy_image(clean, steps, noise)
        predicted_noise = model.predict(noisy, steps)
        torch.testing.assert_close(predicted_noise, noise, rtol=1e-5, atol=1e-6)
        reconstructed = (noisy - (1 - cumulative).sqrt() * predicted_noise) / cumulative.sqrt()
        torch.testing.assert_close(reconstructed, clean, rtol=1e-4, atol=1e-4)

    def test_wrong_velocity_receives_finite_nonzero_gradients(self):
        torch.set_num_threads(1)
        model = VelocityDDPM(FixedPrediction(torch.zeros(2, 3, 32, 32)))
        loss = model.loss(torch.ones(2, 3, 32, 32), torch.tensor([0, 99]),
                          torch.zeros(2, 3, 32, 32))
        loss.backward()
        gradient = model.denoiser.velocity.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_shared_reverse_sampler_reconstructs_an_oracle_clean_image(self):
        torch.set_num_threads(1)
        clean = torch.rand(1, 3, 32, 32) * 2 - 1
        class Oracle(nn.Module):
            def forward(self, image, steps):
                cumulative = model.cumulative_alphas[steps, None, None, None]
                return (cumulative.sqrt() * image - clean) / (1 - cumulative).sqrt()
        model = VelocityDDPM(Oracle())
        generated = model.sample(1, torch.device("cpu"), torch.Generator().manual_seed(42))
        torch.testing.assert_close(generated, clean, rtol=1e-5, atol=1e-5)
