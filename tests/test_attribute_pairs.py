"""Single-attribute pair selection must not silently accept confounded examples."""

import json
from pathlib import Path
import tempfile
import unittest

from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from experiments.attribute_pairs import audit, find_pairs


class AttributePairTests(unittest.TestCase):
    def record(self, name, **values):
        return {'image': name, 'attributes': {k: values.get(k, 0) for k in ATTRIBUTE_VARIANTS}}

    def test_only_requested_field_may_differ(self):
        a = self.record('a.png')
        b = self.record('b.png', face_color=1)
        c = self.record('c.png', face_color=1, hair=1)
        self.assertEqual(find_pairs([c, b, a], 'face_color'), [['a.png', 'b.png']])
        self.assertEqual(find_pairs([a, b, c], 'face_shape'), [])

    def test_same_attribute_does_not_make_an_edit_pair(self):
        self.assertEqual(find_pairs([self.record('a.png'), self.record('b.png')], 'face_color'), [])

    def test_accessory_exception_requires_absence_on_both_images(self):
        a = self.record('a.png', glasses=11)
        b = self.record('b.png', glasses=11, glasses_color=1, face_color=1)
        self.assertEqual(find_pairs([a, b], 'face_color'), [])
        self.assertEqual(find_pairs([a, b], 'face_color', True), [['a.png', 'b.png']])
        a['attributes']['glasses'] = b['attributes']['glasses'] = 0
        self.assertEqual(find_pairs([a, b], 'face_color', True), [])

    def test_invalid_inputs_fail(self):
        a = self.record('a.png')
        with self.assertRaises(ValueError):
            find_pairs([a, a], 'face_color')
        with self.assertRaises(ValueError):
            find_pairs([a], 'hair')
        del a['attributes']['hair']
        with self.assertRaises(ValueError):
            find_pairs([a], 'face_color')

    def test_audit_does_not_read_nontraining_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{'image': 'a.png', 'split': 'train'}, {'image': 'absent.png', 'split': 'test'}]
            (root/'manifest.json').write_text(json.dumps({'records': rows}))
            (root/'a.csv').write_text('\n'.join(f'{k},0,{v}' for k, v in ATTRIBUTE_VARIANTS.items()))
            result = audit(root/'manifest.json', root)
            self.assertEqual(result['training_images'], ['a.png'])
            self.assertFalse(result['exact_pair_training_available'])
