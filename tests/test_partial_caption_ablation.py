"""Partial captions keep whole clauses and remain reproducible across a resume."""

import unittest

import torch

from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from experiments.partial_caption_ablation import PREFIX, face_caption, partial_batch, partial_caption


class PartialCaptionTests(unittest.TestCase):
    def setUp(self):
        self.attributes = {field: 0 for field in ATTRIBUTE_VARIANTS}
        self.caption = caption_from_attributes(self.attributes)

    def test_subsets_include_single_attributes_and_full_captions_in_order(self):
        generator = torch.Generator().manual_seed(42)
        original = self.caption[len(PREFIX):-1].split(", ")
        counts = set()
        for _ in range(300):
            result = partial_caption(self.caption, generator)
            clauses = result[len(PREFIX):-1].split(", ")
            indices = [original.index(clause) for clause in clauses]
            self.assertEqual(indices, sorted(set(indices)))
            counts.add(len(clauses))
        self.assertEqual(counts, set(range(1, 19)))

    def test_batch_rng_is_independent_and_resume_is_exact(self):
        vocabulary = Vocabulary.from_training_captions([self.caption])
        ids, valid = vocabulary.encode(self.caption)
        batch = (torch.zeros(4, 3, 32, 32), torch.from_numpy(ids).repeat(4, 1),
                 torch.from_numpy(valid).repeat(4, 1))
        state = torch.get_rng_state().clone()
        first = partial_batch(batch, vocabulary, 42, 17)
        partial_batch(batch, vocabulary, 42, 18)
        restored = partial_batch(batch, vocabulary, 42, 17)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, restored)))
        self.assertTrue((first[1][:, 0] == vocabulary.token_to_id["<bos>"]).all())
        for ids, valid in zip(first[1], first[2]):
            self.assertEqual(ids[valid][-1], vocabulary.token_to_id["<eos>"])
            self.assertTrue((ids[~valid] == 0).all())

    def test_short_prompt_keeps_only_the_evaluated_attributes(self):
        caption = face_caption(self.attributes)
        self.assertEqual(len(caption.split(",")), 2)
        self.assertIn("skin", caption)
        self.assertIn("face", caption)
        self.assertNotIn("hair", caption)

    def test_non_full_training_caption_rejected(self):
        with self.assertRaises(ValueError):
            partial_caption(face_caption(self.attributes), torch.Generator())
