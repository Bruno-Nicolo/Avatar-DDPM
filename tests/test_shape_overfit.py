"""The tiny shape check keeps its two labels and fits text from training records."""

import json
import tempfile
import unittest
from pathlib import Path

from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.prepare_shape_overfit import prepare


class ShapeOverfitSelectionTests(unittest.TestCase):
    def test_two_shapes_one_color_and_separate_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split, color, shape, count in (
                ("train", 6, 0, 3), ("train", 6, 5, 3),
                ("validation", 6, 0, 2), ("validation", 6, 5, 2),
                ("test", 6, 1, 1),
            ):
                for index in range(count):
                    name = f"{split}-{color}-{shape}-{index}.png"
                    attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
                    attrs["face_color"], attrs["face_shape"] = color, shape
                    (root / name.replace(".png", ".csv")).write_text("\n".join(
                        f"{field},{value},{ATTRIBUTE_VARIANTS[field]}" for field, value in attrs.items()))
                    rows.append({"image": name, "split": split})
            manifest = root / "source.json"
            manifest.write_text(json.dumps({"preprocessing": {"image_size": 32}, "records": rows}))
            output, vocab_path = root / "tiny.json", root / "tiny-vocab.json"
            summary = prepare(manifest, root, output, vocab_path, per_shape=2)
            selected = summary["selected"]
            self.assertEqual([len(selected[key]) for key in selected], [2, 2, 2, 2])
            self.assertFalse(set(selected["train_shape_0"]) & set(selected["validation_shape_0"]))
            self.assertEqual(sum(row["split"] == "test" for row in json.loads(output.read_text())["records"]), 1)
            vocab = Vocabulary.load(vocab_path)
            self.assertNotIn("oval", vocab.tokens)
            self.assertIn("pointed", vocab.tokens)
            self.assertIn("round", vocab.tokens)


if __name__ == "__main__":
    unittest.main()
