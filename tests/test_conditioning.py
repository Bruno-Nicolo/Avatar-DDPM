"""Verify padding isolation, text gradients, and seeded prompt sensitivity."""

import unittest

import torch

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import Vocabulary, caption_from_attributes, tokenize
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.text_encoder import ConditionalUNet, DualResolutionConditionalUNet, MultiScaleConditionalUNet, TextEncoder


class ConditioningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_longest_full_caption_reaches_last_position_in_64x64_training(self):
        attributes = {name: max(range(len(labels)), key=lambda i: len(tokenize(labels[i])))
                      for name, labels in ATTRIBUTE_LABELS.items()}
        vocabulary = Vocabulary.from_training_captions(["a cartoon avatar."])
        ids, valid = vocabulary.encode(caption_from_attributes(attributes))
        ids, valid = torch.from_numpy(ids)[None], torch.from_numpy(valid)[None]
        self.assertEqual(int(valid.sum()), 82)
        model = DDPM(ConditionalUNet(len(vocabulary.tokens), vocabulary.max_length, 8, 64), 25)
        context = model.denoiser.encode_text(ids, valid)
        self.assertEqual(context[0].shape, (1, 82, 64))
        loss = model.loss(torch.randn(1, 3, 64, 64), torch.tensor([10]),
                          torch.randn(1, 3, 64, 64), context)
        loss.backward()
        gradient = model.denoiser.text_encoder.positions.weight.grad[81]
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_masked_tokens_cannot_change_valid_representations(self):
        encoder = TextEncoder(20, 6).eval()
        ids = torch.tensor([[2, 5, 3, 0, 0, 0]])
        valid = ids != 0
        changed = ids.clone()
        changed[~valid] = 19
        with torch.no_grad():
            first = encoder(ids, valid)
            second = encoder(changed, valid)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertEqual(first[~valid].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            encoder(ids, torch.zeros_like(valid))

    def test_padding_length_does_not_change_denoising(self):
        model = ConditionalUNet(20, 6, 8).eval()
        ids = torch.tensor([[2, 5, 3, 0, 0, 0]])
        image = torch.randn(1, 3, 32, 32)
        timesteps = torch.tensor([10])
        with torch.no_grad():
            padded = model(image, timesteps, model.encode_text(ids, ids != 0))
            short = ids[:, :3]
            unpadded = model(image, timesteps, model.encode_text(short, short != 0))
        torch.testing.assert_close(padded, unpadded, atol=1e-6, rtol=1e-5)

    def test_multiscale_text_modulates_high_resolution_features(self):
        model = MultiScaleConditionalUNet(20, 6, 8)
        ids = torch.tensor([[2, 5, 3, 0, 0, 0]])
        image = torch.randn(1, 3, 32, 32)
        context = model.encode_text(ids, ids != 0)
        output = model(image, torch.tensor([10]), context)
        output.square().mean().backward()
        for projection in model.films.values():
            self.assertGreater(projection.weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            model.films["down32"].bias[0] = 0.5
            changed = model(image, torch.tensor([10]), model.encode_text(ids, ids != 0))
        self.assertFalse(torch.equal(output, changed))

    def test_dual_attention_preserves_shared_initialization_and_receives_gradients(self):
        torch.manual_seed(42)
        baseline = ConditionalUNet(20, 6, 8)
        torch.manual_seed(42)
        changed = DualResolutionConditionalUNet(20, 6, 8)
        for name, value in baseline.state_dict().items():
            torch.testing.assert_close(value, changed.state_dict()[name], rtol=0, atol=0)
        lengths = []
        handles = [module.register_forward_pre_hook(lambda module, inputs: lengths.append(inputs[0].shape[1]))
                   for module in (changed.cross_attention16, changed.cross_attention)]
        ids = torch.tensor([[2, 5, 3, 0, 0, 0]])
        context = changed.encode_text(ids, ids != 0)
        output = changed(torch.randn(1, 3, 32, 32), torch.tensor([10]), context)
        for handle in handles:
            handle.remove()
        self.assertEqual(lengths, [256, 64])
        output.square().mean().backward()
        for attention in (changed.cross_attention16, changed.cross_attention):
            self.assertGreater(attention.out_proj.weight.grad.abs().sum().item(), 0)
        self.assertGreater(changed.text_encoder.tokens.weight.grad.abs().sum().item(), 0)
        changed.eval()
        image, times = torch.randn(1, 3, 32, 32), torch.tensor([10])
        with torch.no_grad():
            padded = changed(image, times, changed.encode_text(ids, ids != 0))
            short = ids[:, :3]
            unpadded = changed(image, times, changed.encode_text(short, short != 0))
        torch.testing.assert_close(padded, unpadded, atol=1e-6, rtol=1e-5)

    def test_text_receives_gradients_and_controls_seeded_samples(self):
        model = DDPM(ConditionalUNet(20, 6, 8), 25)
        ids = torch.tensor([[2, 5, 3, 0, 0, 0], [2, 9, 3, 0, 0, 0]])
        valid = ids != 0
        context = model.denoiser.encode_text(ids, valid)
        loss = model.loss(torch.randn(2, 3, 32, 32), torch.tensor([4, 20]),
                          torch.randn(2, 3, 32, 32), context)
        loss.backward()
        for parameter in (model.denoiser.text_encoder.tokens.weight,
                          model.denoiser.text_encoder.layers[0].self_attn.in_proj_weight,
                          model.denoiser.cross_attention.out_proj.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        model.eval()
        with torch.no_grad():
            def sample(index):
                context = model.denoiser.encode_text(ids[index:index+1], valid[index:index+1])
                return model.sample(1, torch.device('cpu'), torch.Generator().manual_seed(12), context)
            a, b = sample(0), sample(1)
            self.assertTrue(torch.equal(a, sample(0)))
            self.assertFalse(torch.equal(a, b))
            self.assertTrue(torch.isfinite(a).all())


if __name__ == '__main__':
    unittest.main()
