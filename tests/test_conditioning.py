"""Verify padding isolation, text gradients, and seeded prompt sensitivity."""

import unittest

import torch

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import Vocabulary, caption_from_attributes, tokenize
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.conditional_unet import ConditionalUNet
from avatar_diffusion.text_encoder import TextEncoder


class ConditioningTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_longest_structured_prompt_reaches_training_and_sampling(self):
        attributes = {
            name: max(range(len(labels)), key=lambda value: len(tokenize(labels[value])))
            for name, labels in ATTRIBUTE_LABELS.items()
        }
        prompt = caption_from_attributes(attributes)
        vocabulary = Vocabulary.from_training_captions([prompt])
        ids, valid = vocabulary.encode(prompt)
        ids, valid = torch.from_numpy(ids)[None], torch.from_numpy(valid)[None]
        model = DDPM(ConditionalUNet(len(vocabulary.tokens), vocabulary.max_length, 8), 25)
        context = model.denoiser.encode_text(ids, valid)
        loss = model.loss(torch.randn(1, 3, 32, 32), torch.tensor([20]),
                          torch.randn(1, 3, 32, 32), context)
        loss.backward()
        last_position_grad = model.denoiser.text_encoder.positions.weight.grad[-1]
        self.assertTrue(torch.isfinite(last_position_grad).all())
        self.assertGreater(last_position_grad.abs().sum().item(), 0)
        with torch.no_grad():
            model.eval()
            context = model.denoiser.encode_text(ids, valid)
            sample = model.sample(1, torch.device("cpu"), torch.Generator().manual_seed(12), context)
        self.assertEqual(sample.shape, (1, 3, 32, 32))
        self.assertTrue(torch.isfinite(sample).all())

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
