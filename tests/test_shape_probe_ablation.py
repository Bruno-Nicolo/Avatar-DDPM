"""Photometric augmentation must preserve geometry and use independent randomness."""

import unittest

import torch

from experiments.shape_probe_ablation import gamma_transform


class ShapeProbeAblationTests(unittest.TestCase):
    def test_endpoints_and_pixel_order_preserved_per_image(self):
        images = torch.linspace(-1, 1, 12).reshape(1, 3, 2, 2).repeat(2, 1, 1, 1)
        result = gamma_transform(images, torch.tensor([.6, 1.6]))
        self.assertEqual(result.shape, images.shape)
        self.assertTrue(torch.equal(result[:, 0, 0, 0], torch.tensor([-1., -1.])))
        self.assertTrue(torch.equal(result[:, -1, -1, -1], torch.tensor([1., 1.])))
        self.assertTrue((result.flatten(1).diff(dim=1) > 0).all())
        self.assertTrue(torch.allclose(gamma_transform(images, 1.), images))
        self.assertFalse(torch.equal(result[0], result[1]))

    def test_invalid_gamma_rejected(self):
        for gamma in (0., -1., float("nan"), torch.ones(3)):
            with self.assertRaises(ValueError):
                gamma_transform(torch.zeros(2, 3, 2, 2), gamma)
