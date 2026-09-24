"""Checks that text fitting respects the training boundary."""

import json
import tempfile
import unittest
from pathlib import Path

from avatar_diffusion.captions import Vocabulary, caption_from_attributes, tokenize
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.prepare_text import prepare


class CaptionTests(unittest.TestCase):
    def test_caption_contains_every_attribute_in_fixed_order(self) -> None:
        attributes = {name: 0 for name in reversed(ATTRIBUTE_VARIANTS)}
        caption = caption_from_attributes(attributes)
        self.assertTrue(caption.startswith("a cartoon avatar with chin length 0, eye angle 0"))
        self.assertEqual(caption.count(", "), 17)
        self.assertEqual(caption, caption_from_attributes(dict(reversed(list(attributes.items())))))

    def test_vocabulary_pads_and_marks_unknown_words(self) -> None:
        vocabulary = Vocabulary.from_training_captions(["a cartoon avatar."])
        ids, mask = vocabulary.encode("blue avatar.")
        self.assertEqual(ids.shape, (vocabulary.max_length,))
        self.assertEqual(mask.sum(), 5)
        self.assertIn(vocabulary.token_to_id["<unk>"], ids)
        self.assertEqual(ids[-1], vocabulary.token_to_id["<pad>"])
        self.assertEqual(tokenize("FACE COLOR 10."), ["face", "color", "10", "."])

    def test_preparation_fits_only_training_caption(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_attributes = {name: 0 for name in ATTRIBUTE_VARIANTS}
            validation_attributes = dict(train_attributes, face_color=10)
            manifest = {
                "records": [
                    {"id": "train", "split": "train", "attributes": train_attributes},
                    {"id": "validation", "split": "validation", "attributes": validation_attributes},
                ]
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            stats = prepare(manifest_path, root / "text")
            saved = json.loads((root / "text" / "vocab.json").read_text(encoding="utf-8"))
            reloaded = Vocabulary.load(root / "text" / "vocab.json")
            self.assertEqual(saved["training_captions"], 1)
            self.assertEqual(reloaded.max_length, saved["max_length"])
            self.assertNotIn("10", saved["tokens"])
            self.assertEqual(stats["unknown_token_counts_by_split"]["validation"], 1)


if __name__ == "__main__":
    unittest.main()
