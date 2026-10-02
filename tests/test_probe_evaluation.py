"""Confusion-matrix orientation and recall for missing validation classes."""

import unittest

import torch

from avatar_diffusion.evaluate_probe import classification_metrics


class ProbeEvaluationTests(unittest.TestCase):
    def test_confusion_counts_and_recalls(self):
        result = classification_metrics(torch.tensor([0, 0, 1, 1, 1]), torch.tensor([0, 1, 1, 2, 2]), 4)
        self.assertEqual(result["confusion_matrix"], [[1, 1, 0, 0], [0, 1, 2, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.assertEqual(result["accuracy"], 0.4)
        self.assertAlmostEqual(result["macro_recall_observed_classes"], (0.5 + 1 / 3) / 2)
        self.assertEqual(result["per_class"][2], {"class": 2, "support": 0, "recall": None})
        self.assertEqual(result["per_class"][3]["recall"], None)

    def test_invalid_labels_are_rejected(self):
        for actual, predicted in (([], []), ([0], [0, 1]), ([-1], [0]), ([0], [2])):
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaises(ValueError):
                    classification_metrics(torch.tensor(actual), torch.tensor(predicted), 2)


if __name__ == "__main__":
    unittest.main()
