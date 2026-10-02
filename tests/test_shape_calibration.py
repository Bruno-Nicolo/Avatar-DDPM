"""Calibration labels must stay in validation; abstentions remain in denominators."""

import tempfile
import unittest
from pathlib import Path

from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.prepare_shape_calibration import score_review, select_examples


class ShapeCalibrationTests(unittest.TestCase):
    def test_selection_is_balanced_deterministic_and_excludes_seen_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            excluded = set()
            for shape in range(7):
                for index in range(4):
                    name = f"validation-{shape}-{index}.png"
                    attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
                    attrs["face_shape"] = shape
                    (root / name).with_suffix(".csv").write_text("\n".join(
                        f"{field},{value},{ATTRIBUTE_VARIANTS[field]}" for field, value in attrs.items()))
                    rows.append({"image": name, "split": "validation"})
                    if index == 0:
                        excluded.add(name)
            rows.extend({"image": f"unread-{split}.png", "split": split}
                        for split in ("train", "test", "compositional_ood"))
            selected = select_examples({"records": rows}, root, excluded)
            self.assertEqual(selected, select_examples({"records": list(reversed(rows))}, root, excluded))
            self.assertEqual(len({row["image"] for row in selected}), 21)
            self.assertFalse(excluded & {row["image"] for row in selected})
            self.assertEqual([sum(row["actual_shape"] == shape for row in selected) for shape in range(7)], [3] * 7)

    def test_abstentions_are_separate_and_all_examples_are_required(self):
        rows = [{"id": "a", "actual_shape": 0}, {"id": "b", "actual_shape": 1},
                {"id": "c", "actual_shape": 2}]
        scores = score_review(rows, {"a": 0, "b": 2, "c": None})
        self.assertEqual((scores["correct"], scores["incorrect"], scores["unjudgeable"]), (1, 1, 1))
        self.assertEqual(scores["confirmed_correct_fraction_all"], 1 / 3)
        self.assertEqual(scores["accuracy_judged"], 0.5)
        self.assertEqual(scores["confusion_matrix"][2][7], 1)
        self.assertIsNone(score_review(rows, {"a": None, "b": None, "c": None})["accuracy_judged"])
        for judgments in ({"a": 0}, {"a": 0, "b": 1, "c": 7}, {"a": True, "b": 1, "c": 2}):
            with self.assertRaises(ValueError):
                score_review(rows, judgments)


if __name__ == "__main__":
    unittest.main()
