"""Small checks for the split boundary and pixel contract."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from avatar_diffusion.data import (
    ATTRIBUTE_VARIANTS,
    AvatarRecord,
    assign_splits,
    choose_heldout_combinations,
    load_normalized_image,
    read_attributes,
)
from avatar_diffusion.prepare_data import prepare as prepare_data


class DataTests(unittest.TestCase):
    def test_preparation_saves_exact_splits_and_training_vocabulary(self) -> None:
        train_attributes = {name: 0 for name in ATTRIBUTE_VARIANTS}
        validation_attributes = dict(train_attributes, eye_color=1)
        records = [
            AvatarRecord("train.png", train_attributes),
            AvatarRecord("validation.png", validation_attributes),
        ]
        assignments = {"train": "train", "validation": "validation"}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("avatar_diffusion.prepare_data.load_split", return_value=(records, [(0, 4)], assignments)):
                prepare_data(output / "raw", output)
                first_bytes = (output / "manifest.json").read_bytes()
                first_vocab = (output / "vocab.json").read_bytes()
                prepare_data(output / "raw", output)
            self.assertEqual(first_bytes, (output / "manifest.json").read_bytes())
            self.assertEqual(first_vocab, (output / "vocab.json").read_bytes())
            manifest = json.loads(first_bytes)
            self.assertEqual([row["split"] for row in manifest["records"]], ["train", "validation"])
            self.assertEqual(manifest["preprocessing"]["image_size"], 32)

            vocabulary = json.loads((output / "vocab.json").read_text())
            self.assertNotIn("blue", vocabulary["tokens"])
            self.assertEqual(vocabulary["max_length"], 82)

    def test_heldout_pairs_never_enter_training_or_ordinary_tests(self) -> None:
        records = []
        for color in range(4):
            for shape in range(4):
                for repeat in range(10):
                    attributes = {name: 0 for name in ATTRIBUTE_VARIANTS}
                    attributes.update(face_color=color, face_shape=shape)
                    records.append(AvatarRecord(f"cs{color}{shape}{repeat:02}.png", attributes))

        heldout = choose_heldout_combinations(records, min_examples=10)
        first = assign_splits(records, heldout, seed=42)
        self.assertEqual(first, assign_splits(records, heldout, seed=42))
        self.assertEqual(len(heldout), 2)
        self.assertNotEqual(heldout[0][0], heldout[1][0])
        self.assertNotEqual(heldout[0][1], heldout[1][1])
        for record in records:
            pair = (record.attributes["face_color"], record.attributes["face_shape"])
            self.assertEqual(first[record.id] == "compositional_ood", pair in heldout)

    def test_csv_rejects_missing_attributes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "avatar.csv"
            path.write_text('"face_shape", 0, 7\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_attributes(path)

    def test_transparent_pixels_become_white_and_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "avatar.png"
            image = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
            image.putpixel((0, 0), (255, 0, 0, 255))
            image.save(path)
            pixels = load_normalized_image(path, size=2)
            self.assertEqual(pixels.shape, (3, 2, 2))
            self.assertEqual(pixels.dtype, np.float32)
            np.testing.assert_allclose(pixels[:, 0, 0], [1, -1, -1])
            np.testing.assert_allclose(pixels[:, 1, 1], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
