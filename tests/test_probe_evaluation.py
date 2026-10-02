"""Confusion-matrix orientation and recall for missing validation classes."""

import unittest

import torch

from avatar_diffusion.evaluate_probe import classification_metrics, select_shape_examples


class ProbeEvaluationTests(unittest.TestCase):
    def test_visual_selection_uses_largest_cells_and_correct_controls(self):
        def row(name, actual, predicted):
            return {"image": name, "actual": {"face_shape": actual}, "predicted": {"face_shape": predicted}}
        rows = [row("z.png", 3, 1), row("b.png", 3, 1), row("a.png", 3, 1),
                row("c.png", 6, 5), row("ref3.png", 3, 3), row("ref1.png", 1, 1)]
        selected = select_shape_examples(rows)
        self.assertEqual(selected, select_shape_examples(list(reversed(rows))))
        self.assertEqual(selected[0], {"actual_shape": 3, "predicted_shape": 1,
                                      "cell_count": 3, "errors": ["a.png", "b.png"],
                                      "actual_control": "ref3.png", "predicted_control": "ref1.png"})
        self.assertIsNone(selected[1]["actual_control"])
        self.assertEqual(select_shape_examples([row("correct.png", 0, 0)]), [])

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
