"""Verify attention reuse, padding isolation and gradients at both resolutions."""

import unittest
from unittest.mock import patch

import torch

from avatar_diffusion.reference_model import ReferenceConditionalUNet as ConditionalUNet
from experiments.shared_attention_ablation import SharedAttentionUNet


class SharedAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_parameter_count_and_initial_weights_match_control(self):
        control = ConditionalUNet(135, 82, 32)
        torch.manual_seed(42)
        candidate = SharedAttentionUNet(135, 82, 32)
        self.assertEqual(sum(p.numel() for p in candidate.parameters()), 413827)
        self.assertEqual(control.state_dict().keys(), candidate.state_dict().keys())
        for key, weight in control.state_dict().items():
            torch.testing.assert_close(weight, candidate.state_dict()[key], rtol=0, atol=0)

    def test_both_attention_applications_receive_gradients(self):
        model = SharedAttentionUNet(20, 6, 8)
        ids = torch.tensor([[2, 5, 3, 0, 0, 0]])
        context = model.encode_text(ids, ids != 0)
        with patch.object(model, "condition", wraps=model.condition) as attention:
            prediction = model(torch.randn(1, 3, 32, 32), torch.tensor([20]), context)
        features = [call.args[0] for call in attention.call_args_list]
        self.assertEqual([value.shape[-2:] for value in features], [(16, 16), (8, 8)])
        for value in features:
            value.retain_grad()
        prediction.square().mean().backward()
        for value in features:
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(value.grad.abs().sum().item(), 0)
        self.assertGreater(model.cross_attention.out_proj.weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.text_encoder.tokens.weight.grad.abs().sum().item(), 0)

    def test_padding_cannot_change_either_conditioning_application(self):
        model = SharedAttentionUNet(20, 6, 8).eval()
        ids = torch.tensor([[2, 5, 3, 0, 0, 0]])
        image, timesteps = torch.randn(1, 3, 32, 32), torch.tensor([20])
        with torch.no_grad():
            padded = model(image, timesteps, model.encode_text(ids, ids != 0))
            short = ids[:, :3]
            unpadded = model(image, timesteps, model.encode_text(short, short != 0))
        torch.testing.assert_close(padded, unpadded, atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
