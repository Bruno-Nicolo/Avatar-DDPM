"""Quality-score prompts must be fresh and balanced across held-out pairs."""

import tempfile
import unittest
from pathlib import Path

from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.evaluate_quality import choose_records


class QualitySelectionTests(unittest.TestCase):
    def test_disjoint_deterministic_ood_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for color, shape in ((0, 4), (4, 6)):
                for index in range(55):
                    name = f"{color}-{shape}-{index}.png"
                    attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
                    attrs["face_color"], attrs["face_shape"] = color, shape
                    (root / name.replace(".png", ".csv")).write_text("\n".join(
                        f"{field},{value},{ATTRIBUTE_VARIANTS[field]}" for field, value in attrs.items()))
                    rows.append({"image": name, "split": "compositional_ood"})
            manifest = {"records": rows, "split": {"heldout_pairs": [[0, 4], [4, 6]]}}
            excluded = {"0-4-0.png", "4-6-0.png"}
            selected = choose_records(manifest, root, "compositional_ood", 100, excluded)
            self.assertEqual(selected, choose_records(manifest, root, "compositional_ood", 100, excluded))
            self.assertEqual(len(selected), len(set(selected)))
            self.assertFalse(excluded & set(selected))
            self.assertEqual(sum(name.startswith("0-4-") for name in selected), 50)
            self.assertEqual(sum(name.startswith("4-6-") for name in selected), 50)


if __name__ == "__main__":
    unittest.main()
