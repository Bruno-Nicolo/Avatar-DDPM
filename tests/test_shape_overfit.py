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

    def test_matched_selection_balances_hair_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            hair = {(0, 0): 27, (5, 0): 35, (0, 1): 43, (5, 1): 45}
            for split in ("train", "validation"):
                for shape in (0, 5):
                    for group in (0, 1):
                        name = f"{split}-{shape}-{group}.png"
                        attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
                        attrs.update(face_color=6, face_shape=shape, hair=hair[shape, group],
                                     hair_color=group, glasses=11, facial_hair=14)
                        (root / name.replace(".png", ".csv")).write_text("\n".join(
                            f"{field},{value},{ATTRIBUTE_VARIANTS[field]}" for field, value in attrs.items()))
                        rows.append({"image": name, "split": split})
            manifest = root / "source.json"
            manifest.write_text(json.dumps({"preprocessing": {"image_size": 32}, "records": rows}))
            output, vocab_path = root / "tiny.json", root / "tiny-vocab.json"
            summary = prepare(manifest, root, output, vocab_path, selection="matched-hair")
            chosen = json.loads(output.read_text())["shape_overfit"]["matched_training_pairs"]
            self.assertEqual({pair["hair_group"] for pair in chosen},
                             {"hair in a high bun", "short side swept hair"})
            self.assertEqual({pair["hair_color"] for pair in chosen}, {0, 1})
            self.assertEqual(set(summary["selected"]["train_shape_0"]),
                             {pair["shape_0_image"] for pair in chosen})
            self.assertEqual(set(summary["selected"]["train_shape_5"]),
                             {pair["shape_1_image"] for pair in chosen})
            hair_vocab = root / "hair-vocab.json"
            prepare(manifest, root, output, hair_vocab, selection="matched-hair",
                    caption_style="face-pair-hair")
            tokens = Vocabulary.load(hair_vocab).tokens
            self.assertIn("bun", tokens)
            self.assertIn("swept", tokens)


if __name__ == "__main__":
    unittest.main()
