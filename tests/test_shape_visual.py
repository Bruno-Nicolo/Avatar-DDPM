"""Visual evaluation must preserve split boundaries and single-attribute edits."""

import tempfile
import unittest
from pathlib import Path

from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.evaluate_shape_visual import select_cases


class ShapeVisualTests(unittest.TestCase):
    def test_selection_uses_validation_prompts_and_training_references_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split, count in (("train", 3), ("validation", 2)):
                for shape in range(7):
                    for index in range(count):
                        name = f"{split}-{shape}-{index}.png"
                        attributes = {field: 0 for field in ATTRIBUTE_VARIANTS}
                        attributes["face_shape"] = shape
                        (root / name).with_suffix(".csv").write_text("\n".join(
                            f"{field},{value},{ATTRIBUTE_VARIANTS[field]}" for field, value in attributes.items()))
                        rows.append({"image": name, "split": split})
            rows.extend([{"image": "unread-test.png", "split": "test"},
                         {"image": "unread-ood.png", "split": "compositional_ood"}])
            cases, references = select_cases({"records": rows}, root)
            self.assertEqual((cases, references), select_cases({"records": list(reversed(rows))}, root))
            self.assertEqual(len(cases), 7)
            for shape, row in enumerate(cases):
                self.assertTrue(row["image"].startswith("validation-"))
                original, edited = row["original_attributes"], row["edited_attributes"]
                self.assertEqual(original["face_shape"], shape)
                self.assertEqual(edited["face_shape"], (shape + 3) % 7)
                self.assertEqual([field for field in original if original[field] != edited[field]], ["face_shape"])
                self.assertEqual(len(set(references[str(shape)])), 3)
                self.assertTrue(all(name.startswith(f"train-{shape}-") for name in references[str(shape)]))
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                select_cases({"records": [row for row in rows if not row["image"].startswith("train-0-")]}, root)


if __name__ == "__main__":
    unittest.main()
