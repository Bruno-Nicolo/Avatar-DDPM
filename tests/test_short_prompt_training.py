"""Targeted supervision must preserve labels and independent training RNG state."""

import random
import unittest

import torch

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from experiments.short_prompt_training import short_batch, training_caption


class ShortPromptTrainingTests(unittest.TestCase):
    def caption(self, beard):
        attributes = {field: 0 for field in ATTRIBUTE_VARIANTS}
        attributes.update(face_shape=5, facial_hair=beard, hair=6)
        return caption_from_attributes(attributes)

    def test_short_descriptions_preserve_negative_beard_and_hair_meaning(self):
        for beard in (2, 14):
            full = self.caption(beard)
            rng = random.Random(42)
            observed = {training_caption(full, rng) for _ in range(100)}
            self.assertIn(full, observed)
            short = observed - {full}
            self.assertTrue(short)
            for prompt in short:
                clauses = prompt.removeprefix('a cartoon avatar with ').removesuffix('.').split(', ')
                self.assertEqual(len(clauses), 3)
                self.assertEqual(clauses[0], 'a round face')
                self.assertIn(clauses[2], ('long tight curls', 'long curly hair'))
                allowed = ('no facial hair',) if beard == 14 else ('a full beard', 'with facial hair')
                self.assertIn(clauses[1], allowed)

    def test_batch_is_exact_at_resume_without_changing_global_rng_or_images(self):
        caption = self.caption(2)
        vocab = Vocabulary.from_training_captions([caption_from_attributes(
            {field: min(i, n - 1) for field, n in ATTRIBUTE_VARIANTS.items()})
            for i in range(111)])
        ids, valid = vocab.encode(caption)
        batch = (torch.zeros(16, 3, 32, 32), torch.from_numpy(ids).repeat(16, 1),
                 torch.from_numpy(valid).repeat(16, 1))
        state = torch.get_rng_state().clone()
        python_state = random.getstate()
        first = short_batch(batch, vocab, 42, 32000)
        short_batch(batch, vocab, 42, 32001)
        restored = short_batch(batch, vocab, 42, 32000)
        self.assertIs(first[0], batch[0])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, restored)))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(python_state, random.getstate())
        self.assertFalse(((first[1] == 1) & first[2]).any())

    def test_incomplete_caption_rejected(self):
        with self.assertRaises(ValueError):
            training_caption('a cartoon avatar with a round face.', random.Random(42))


if __name__ == '__main__':
    unittest.main()
