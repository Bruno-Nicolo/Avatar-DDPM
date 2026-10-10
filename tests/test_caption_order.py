"""Clause permutations preserve complete supervision and independent randomness."""

from collections import Counter
import random
import unittest

from avatar_diffusion.captions import caption_from_attributes, maximum_caption_length, tokenize
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from experiments.caption_order import PREFIX, paired_interval, reorder_caption


class CaptionOrderTests(unittest.TestCase):
    def test_permutations_preserve_all_phrases_and_token_capacity(self):
        for attrs in ({name:0 for name in ATTRIBUTE_VARIANTS},
                      {name:count-1 for name,count in ATTRIBUTE_VARIANTS.items()}):
            caption=caption_from_attributes(attrs)
            parts=caption[len(PREFIX):-1].split(', ')
            for mode in ('reverse','shuffle'):
                changed=reorder_caption(caption,mode)
                self.assertEqual(Counter(parts),Counter(changed[len(PREFIX):-1].split(', ')))
                self.assertEqual(Counter(tokenize(caption)),Counter(tokenize(changed)))
                self.assertLessEqual(len(tokenize(changed))+2,maximum_caption_length())
                self.assertNotEqual(changed,caption)

    def test_shuffle_is_deterministic_and_does_not_consume_global_randomness(self):
        caption=caption_from_attributes({name:0 for name in ATTRIBUTE_VARIANTS})
        state=random.getstate()
        self.assertEqual(reorder_caption(caption,'shuffle'),reorder_caption(caption,'shuffle'))
        self.assertEqual(state,random.getstate())
        self.assertNotEqual(reorder_caption(caption,'shuffle',1),reorder_caption(caption,'shuffle',2))

    def test_rejects_incomplete_captions_or_unknown_mode(self):
        caption=caption_from_attributes({name:0 for name in ATTRIBUTE_VARIANTS})
        for prompt,mode in [('short caption','reverse'),(PREFIX+'one.','reverse'),(caption,'bad')]:
            with self.assertRaises(ValueError):
                reorder_caption(prompt,mode)

    def test_interval_is_prompt_level_and_reproducible(self):
        self.assertEqual(paired_interval([.02]*16),[.02,.02])
        self.assertEqual(paired_interval([-.02,.03]),paired_interval([-.02,.03]))
