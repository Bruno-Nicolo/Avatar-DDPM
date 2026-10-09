"""Check paired KID uncertainty against identical and clearly different panels."""

from importlib.util import find_spec
import unittest

import torch

from experiments.compare_quality import compare_features


@unittest.skipUnless(find_spec("torch_fidelity"), "Requires optional metrics dependencies")
class QualityComparisonTests(unittest.TestCase):
    def test_identical_models_have_zero_difference_and_zero_interval(self):
        generator = torch.Generator().manual_seed(17)
        real, generated = (torch.randn(8, 4, generator=generator) for _ in range(2))
        result = compare_features(real, generated, generated.clone())
        self.assertEqual(result["difference"], 0)
        self.assertEqual(result["paired_95_interval"], [0, 0])

    def test_obvious_distribution_improvement_has_negative_difference(self):
        real = torch.zeros(8, 4)
        result = compare_features(real, torch.ones_like(real), real.clone())
        self.assertLess(result["difference"], 0)
        self.assertLess(result["paired_95_interval"][1], 0)

    def test_different_prompt_counts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "matching"):
            compare_features(torch.zeros(8, 4), torch.zeros(7, 4), torch.zeros(8, 4))


if __name__ == "__main__":
    unittest.main()
