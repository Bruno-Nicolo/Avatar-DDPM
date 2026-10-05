"""Tracing must preserve native sampler outputs and clean up hooks on errors."""

import unittest

import torch

from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.sample_conditional import sample_prompt
from avatar_diffusion.text_encoder import ConditionalUNet
from avatar_diffusion.trace_reverse_chain import trace_prompt


class ReverseChainTests(unittest.TestCase):
    def test_trace_matches_native_sampler_and_seeded_start_without_changing_weights(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        vocabulary=Vocabulary.from_training_captions(['a cartoon avatar'])
        model=DDPM(ConditionalUNet(len(vocabulary.tokens),vocabulary.max_length,8),25).eval()
        weights={name:value.clone() for name,value in model.state_dict().items()}
        original=sample_prompt(model,vocabulary,'a cartoon avatar',7)
        final,snapshots=trace_prompt(model,vocabulary,'a cartoon avatar',7,[24,10,0])
        self.assertTrue(torch.equal(original,final))
        initial=torch.randn((1,3,32,32),generator=torch.Generator().manual_seed(7))[0]
        self.assertTrue(torch.equal(initial,snapshots['latent'][0]))
        self.assertEqual(snapshots['epsilon'].shape,(3,3,32,32))
        self.assertTrue((snapshots['x0'].abs()<=1).all())
        self.assertEqual(len(model.denoiser._forward_hooks),0)
        with self.assertRaises(ValueError):
            trace_prompt(model,vocabulary,'@bad',7,[24])
        self.assertEqual(len(model.denoiser._forward_hooks),0)
        for name,value in model.state_dict().items():
            self.assertTrue(torch.equal(weights[name],value),name)


if __name__=='__main__':
    unittest.main()
