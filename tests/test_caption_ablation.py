"""Verify that the experimental captions retain visible control attributes."""

import unittest

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from experiments.caption_ablation import visible_caption


class CaptionAblationTests(unittest.TestCase):
    def test_absent_accessories_and_hair_have_no_color_claim(self):
        attributes = {name: 0 for name in ATTRIBUTE_VARIANTS}
        attributes["glasses"] = 11
        caption = visible_caption(attributes)
        self.assertIn("no glasses", caption)
        self.assertIn("a bald head", caption)
        self.assertNotIn("frames", caption)
        self.assertNotIn("blond hair", caption)
        attributes["glasses"] = 0
        attributes["hair"] = 2
        caption = visible_caption(attributes)
        self.assertIn("black glasses frames", caption)
        self.assertIn("pale blond hair", caption)

    def test_single_attribute_edit_changes_only_its_clause(self):
        attributes = {name: 0 for name in ATTRIBUTE_VARIANTS}
        first = visible_caption(attributes)
        attributes["face_color"] = 4
        second = visible_caption(attributes)
        self.assertEqual(first.replace(ATTRIBUTE_LABELS["face_color"][0],
                                       ATTRIBUTE_LABELS["face_color"][4]), second)
