"""Conditioning instrumentation must observe and restore the actual prediction path."""

import unittest

import torch

from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.inspect_conditioning import encode_contexts, gradient_metrics, trace_prediction
from avatar_diffusion.text_encoder import ConditionalUNet


class ConditioningInspectionTests(unittest.TestCase):
    def test_hooks_are_observational_and_ablation_restores_model(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        vocabulary = Vocabulary.from_training_captions(['a cartoon avatar'])
        model = DDPM(ConditionalUNet(len(vocabulary.tokens), vocabulary.max_length, 8), 25).eval()
        cases = [{'prompts': dict.fromkeys(('original', 'color', 'shape'), 'a cartoon avatar')}]
        context = encode_contexts(model, vocabulary, cases)['original']
        image, times = torch.randn(1, 3, 32, 32), torch.tensor([10])
        weights = {name: value.clone() for name, value in model.state_dict().items()}
        with torch.no_grad():
            original = model.predict(image, times, context)
            observed, trace = trace_prediction(model, image, times, context)
            self.assertTrue(torch.equal(original, observed))
            self.assertEqual(trace['features'].shape, (1, 16, 8, 8))
            self.assertEqual(trace['attention'].shape, (1, 64, 16))
            ablated, _ = trace_prediction(model, image, times, context, True)
            self.assertFalse(torch.equal(original, ablated))
            self.assertTrue(torch.equal(original, model.predict(image, times, context)))
        with self.assertRaises(ValueError):
            trace_prediction(model, image[:, :, :16], times, context)
        self.assertEqual(len(model.denoiser.middle._forward_hooks), 0)
        self.assertEqual(len(model.denoiser.cross_attention._forward_hooks), 0)
        gradients = gradient_metrics(model, vocabulary, cases, image, times, torch.randn_like(image))
        self.assertTrue(gradients['parameter_grad_buffers_empty'])
        self.assertGreater(gradients['encoded_context_gradient_rms'], 0)
        self.assertTrue(all(value > 0 for value in gradients['parameter_gradient_rms'].values()))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(weights[name], value), name)


if __name__ == '__main__':
    unittest.main()
