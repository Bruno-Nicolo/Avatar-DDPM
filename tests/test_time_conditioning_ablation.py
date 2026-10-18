"""Verify an isolated extra text route before spending compute on its ablation."""

import unittest

import torch

from avatar_diffusion.reference_model import ReferenceConditionalUNet as ConditionalUNet
from experiments.time_conditioning_ablation import TimeConditionedUNet


class TimeConditioningAblationTests(unittest.TestCase):
    def test_zero_projection_starts_with_the_control_predictions(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        control = ConditionalUNet(20, 6, 8)
        torch.manual_seed(42)
        candidate = TimeConditionedUNet(20, 6, 8)
        ids = torch.tensor([[2, 5, 3, 0, 0, 0]])
        context = control.encode_text(ids, ids != 0)
        image, time = torch.randn(1, 3, 32, 32), torch.tensor([50])
        expected = control(image, time, context)
        actual = candidate(image, time, context)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().mean().backward()
        self.assertGreater(candidate.text_to_time.weight.grad.abs().sum().item(), 0)

    def test_padding_is_ignored_after_the_projection_has_learned(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = TimeConditionedUNet(20, 6, 8).eval()
        torch.nn.init.normal_(model.text_to_time.weight, std=.1)
        ids = torch.tensor([[2, 5, 3, 0, 0, 0]])
        image, time = torch.randn(1, 3, 32, 32), torch.tensor([50])
        with torch.no_grad():
            full = model(image, time, model.encode_text(ids, ids != 0))
            short = ids[:, :3]
            unpadded = model(image, time, model.encode_text(short, short != 0))
        torch.testing.assert_close(full, unpadded, rtol=1e-5, atol=1e-6)

    def test_parameter_increase_stays_within_two_percent(self):
        control = ConditionalUNet(135, 82, 32)
        candidate = TimeConditionedUNet(135, 82, 32)
        count = lambda model: sum(p.numel() for p in model.parameters())
        self.assertEqual(count(candidate) - count(control), 8192)
        self.assertLessEqual(count(candidate) / count(control), 1.02)
