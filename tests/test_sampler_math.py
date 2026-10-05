"""Independent Gaussian posterior and complete native-chain checks."""

import unittest
from unittest.mock import patch

import torch

from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.verify_sampler import verify


class SamplerMathTests(unittest.TestCase):
    def test_ideal_denoiser_reconstructs_nonconstant_targets_at_both_resolutions(self):
        for size in (32, 64):
            target = torch.linspace(-1, 1, 3 * size * size).reshape(3, size, size)
            result, samples = verify(target, seeds=(0, 1))
            self.assertTrue(result['passed'], result)
            self.assertEqual(samples.shape, (2, 3, size, size))

    def test_oracle_endpoint_alone_cannot_hide_wrong_posterior_variance(self):
        original = DDPM.__init__

        def wrong_variance(model, *args, **kwargs):
            original(model, *args, **kwargs)
            model.posterior_variance.mul_(2)

        with patch.object(DDPM, '__init__', wrong_variance):
            result, _ = verify(torch.zeros(3, 32, 32), seeds=(0,))
        self.assertFalse(result['passed'])
        self.assertGreater(result['rows'][0]['maximum_trajectory_absolute_error'], result['trajectory_tolerance'])
        self.assertLess(result['rows'][0]['final_maximum_absolute_error'], result['trajectory_tolerance'])


if __name__ == '__main__':
    unittest.main()
