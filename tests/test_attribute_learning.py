"""Tiny-set diagnostics must isolate attributes and preserve actual inference prompts."""

from collections import Counter
import random
import unittest

from avatar_diffusion.captions import caption_from_attributes,tokenize
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from experiments.attribute_learning import COLORS,SHAPES,altered_attributes,ordered_prompt,select_targets


class AttributeLearningTests(unittest.TestCase):
    def attributes(self):
        a={field:0 for field in ATTRIBUTE_VARIANTS}
        a.update(glasses=11,facial_hair=14)
        return a

    def population(self):
        labels={}
        for c in COLORS:
            for s in SHAPES:
                for suffix in ('a','b'):
                    labels[f'{c}-{s}-{suffix}.png']={**self.attributes(),'face_color':c,'face_shape':s}
        labels['not-clear.png']={**self.attributes(),'face_color':0,'face_shape':0,'glasses':0}
        return labels

    def test_selection_balances_crossed_cells_and_excludes_occluded_metadata(self):
        labels=self.population()
        state=random.getstate()
        selected=select_targets(list(labels),labels)
        self.assertEqual(state,random.getstate())
        self.assertEqual(selected,select_targets(list(reversed(labels)),labels))
        self.assertEqual(len(selected),8)
        self.assertNotIn('not-clear.png',selected)
        self.assertEqual(Counter((labels[n]['face_color'],labels[n]['face_shape']) for n in selected),
                         Counter({(c,s):1 for c in COLORS for s in SHAPES}))

    def test_missing_cell_is_an_error_not_a_fallback(self):
        labels=self.population()
        labels={n:a for n,a in labels.items() if (a['face_color'],a['face_shape'])!=(10,5)}
        with self.assertRaises(ValueError):
            select_targets(list(labels),labels)

    def test_contradiction_changes_exactly_one_field_without_mutating_source(self):
        a=self.attributes()
        for field in ('face_color','face_shape'):
            changed=altered_attributes(a,field)
            self.assertEqual([k for k in a if a[k]!=changed[k]],[field])
            self.assertEqual(a,self.attributes())
        with self.assertRaises(ValueError):
            altered_attributes(a,'hair')

    def test_ordered_prompt_keeps_all_words_and_canonical_text_exact(self):
        a=self.attributes()
        original=caption_from_attributes(a)
        self.assertEqual(ordered_prompt(a,'canonical'),original)
        for mode in ('reverse','shuffle'):
            prompt=ordered_prompt(a,mode)
            self.assertNotEqual(prompt,original)
            self.assertEqual(Counter(tokenize(prompt)),Counter(tokenize(original)))
            self.assertEqual(prompt,ordered_prompt(a,mode))
