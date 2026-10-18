"""Check supervision gradients and frozen teacher state, including reconstruction algebra."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from avatar_diffusion.attribute_probe import AttributeProbe
from avatar_diffusion.color_conditioning import conditioning_loss, load_teacher
from avatar_diffusion.ddpm import DDPM


class NoiseParameter(torch.nn.Module):
    def __init__(self, noise):
        super().__init__()
        self.noise = torch.nn.Parameter(noise.clone())

    def forward(self, image, timesteps):
        return self.noise


class ColorConditioningTests(unittest.TestCase):
    def test_ce_reconstructs_clean_and_backpropagates_without_changing_teacher(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        clean = torch.rand(2, 3, 32, 32) - .5
        noise = torch.randn_like(clean)
        model = DDPM(NoiseParameter(noise), 100)
        teacher = AttributeProbe().eval().requires_grad_(False)
        before = {k: v.clone() for k, v in teacher.state_dict().items()}
        steps = torch.tensor([1, 35])
        targets = torch.tensor([0, 4])
        mse, ce = conditioning_loss(model, teacher, clean, steps, noise, None, targets)
        expected = (model.cumulative_alphas[steps] * F.cross_entropy(teacher(clean)[0], targets, reduction="none")).mean()
        self.assertAlmostEqual(mse.item(), 0)
        torch.testing.assert_close(ce, expected)
        ce.backward()
        self.assertGreater(model.denoiser.noise.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in teacher.state_dict().items()))

    def test_evaluation_judge_cannot_be_used_as_teacher(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "probe.pt"
            torch.save({"activation": "gelu", "model": AttributeProbe().state_dict()}, path)
            with self.assertRaisesRegex(ValueError, "separate"):
                load_teacher(path, "cpu")
            torch.save({"activation": "gelu", "role": "color_training_teacher", "validation_color_accuracy": .89}, path)
            with self.assertRaisesRegex(ValueError, "90%"):
                load_teacher(path, "cpu")
