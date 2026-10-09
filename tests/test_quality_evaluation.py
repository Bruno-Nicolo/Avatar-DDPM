"""Protect the quality panel's validation boundary and pixel conversion."""

import unittest

import torch

from avatar_diffusion.evaluate_quality import quantize, select_names


class QualityEvaluationTests(unittest.TestCase):
    def test_quality_selection_is_validation_only_and_independent_of_other_splits(self):
        manifest = {"records": [{"image": f"val-{index}.png", "split": "validation"} for index in range(8)]}
        chosen = select_names(manifest, 4, 31415)
        manifest["records"].extend([
            {"image": "unreadable-train.png", "split": "train"},
            {"image": "unreadable-test.png", "split": "test"},
            {"image": "unreadable-ood.png", "split": "compositional_ood"}])
        self.assertEqual(chosen, select_names(manifest, 4, 31415))
        self.assertEqual(len(set(chosen)), 4)
        self.assertTrue(all(name.startswith("val-") for name in chosen))
        with self.assertRaises(ValueError):
            select_names(manifest, 9, 31415)

    def test_inception_receives_rounded_rgb_uint8_with_no_rescale_asymmetry(self):
        pixels = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
        expected = torch.tensor([0, 0, 128, 255, 255], dtype=torch.uint8)
        torch.testing.assert_close(quantize(pixels), expected)


if __name__ == "__main__":
    unittest.main()
