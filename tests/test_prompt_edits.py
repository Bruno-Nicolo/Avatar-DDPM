"""Single-attribute diagnostics must preserve source splits and all other caption fields."""

import tempfile
import unittest
from pathlib import Path

from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.evaluate_prompt_edits import select_edits


class PromptEditTests(unittest.TestCase):
    def test_edits_change_one_attribute_and_use_only_training_seen_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records, validation = [], []
            heldout = {(0, 4), (4, 6)}

            def write(name, color, shape, split):
                attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
                attrs.update(face_color=color, face_shape=shape)
                (root / name).with_suffix('.csv').write_text('\n'.join(
                    f'{field},{value},{ATTRIBUTE_VARIANTS[field]}' for field, value in attrs.items()))
                records.append({'image': name, 'split': split})

            for color in range(11):
                for shape in range(7):
                    if (color, shape) not in heldout:
                        write(f't-{color:02d}-{shape}.png', color, shape, 'train')
            for index in range(8):
                name = f'v-{index:02d}.png'
                write(name, index, index % 7, 'validation')
                validation.append(name)
            # Missing CSVs make any accidental test/OOD access fail this test.
            records += [{'image': 'test.png', 'split': 'test'},
                        {'image': 'ood.png', 'split': 'compositional_ood'}]
            manifest = {'records': records}
            cases, shapes, colors = select_edits(manifest, root, validation, None)
            self.assertEqual(cases, select_edits(manifest, root, validation, None)[0])
            self.assertEqual([case['image'] for case in cases], validation)
            self.assertEqual(len(shapes), 7)
            self.assertTrue(all(len(names) == 3 for names in shapes.values()))
            self.assertEqual(len(colors), 11)
            for case in cases:
                original = case['attributes']['original']
                for kind, field in (('color', 'face_color'), ('shape', 'face_shape')):
                    edited = case['attributes'][kind]
                    self.assertEqual({key for key in original if original[key] != edited[key]}, {field})
                    self.assertNotIn((edited['face_color'], edited['face_shape']), heldout)
                    self.assertNotEqual(case['prompts']['original'], case['prompts'][kind])
            with self.assertRaises(ValueError):
                select_edits(manifest, root, validation[:7], None)
            with self.assertRaises(ValueError):
                select_edits(manifest, root, validation, ('face_color',))


if __name__ == '__main__':
    unittest.main()
