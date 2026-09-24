"""Small checks for the split boundary and pixel contract."""

import tempfile
import unittest
from pathlib import Path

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


class DataTests(unittest.TestCase):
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
