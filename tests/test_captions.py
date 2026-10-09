"""Checks that text fitting respects the training boundary."""

import unittest

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import Vocabulary, caption_from_attributes, tokenize
from avatar_diffusion.data import ATTRIBUTE_VARIANTS


class CaptionTests(unittest.TestCase):
    def test_capacity_covers_longest_values_combined_even_if_unseen_in_training(self) -> None:
        shortest = {
            name: min(range(len(labels)), key=lambda value: len(tokenize(labels[value])))
            for name, labels in ATTRIBUTE_LABELS.items()
        }
        longest = {
            name: max(range(len(labels)), key=lambda value: len(tokenize(labels[value])))
            for name, labels in ATTRIBUTE_LABELS.items()
        }
        training = [
            caption_from_attributes(shortest | {name: value})
            for name, labels in ATTRIBUTE_LABELS.items()
            for value in range(len(labels))
        ]
        prompt = caption_from_attributes(longest)
        required = len(tokenize(prompt)) + 2
        self.assertEqual(required, 82)
        self.assertLess(max(len(tokenize(caption)) + 2 for caption in training), required)
        vocabulary = Vocabulary.from_training_captions(training)
        self.assertEqual(vocabulary.max_length, required)
        ids, mask = vocabulary.encode(prompt)
        self.assertEqual(mask.sum(), required)
        self.assertEqual(ids[-1], vocabulary.token_to_id["<eos>"])
        self.assertNotIn(vocabulary.token_to_id["<unk>"], ids)

    def test_caption_contains_every_attribute_in_fixed_order(self) -> None:
        attributes = {name: 0 for name in reversed(ATTRIBUTE_VARIANTS)}
        caption = caption_from_attributes(attributes)
        self.assertTrue(caption.startswith("a cartoon avatar with a short chin, inward angled eyes"))
        self.assertEqual(caption.count(", "), 17)
        self.assertFalse(any(character.isdigit() for character in caption))
        self.assertEqual(caption, caption_from_attributes(dict(reversed(list(attributes.items())))))

    def test_labels_cover_every_variant_and_keep_ood_values_distinct(self) -> None:
        self.assertEqual(ATTRIBUTE_LABELS.keys(), ATTRIBUTE_VARIANTS.keys())
        for name, variants in ATTRIBUTE_VARIANTS.items():
            self.assertEqual(len(ATTRIBUTE_LABELS[name]), variants)
            self.assertTrue(all(not any(char.isdigit() for char in label) for label in ATTRIBUTE_LABELS[name]))
        for name in ("face_color", "face_shape"):
            self.assertEqual(len(set(ATTRIBUTE_LABELS[name])), ATTRIBUTE_VARIANTS[name])

    def test_vocabulary_pads_and_marks_unknown_words(self) -> None:
        vocabulary = Vocabulary.from_training_captions(["a cartoon avatar."])
        ids, mask = vocabulary.encode("blue avatar.")
        self.assertEqual(ids.shape, (vocabulary.max_length,))
        self.assertEqual(mask.sum(), 5)
        self.assertIn(vocabulary.token_to_id["<unk>"], ids)
        self.assertEqual(ids[-1], vocabulary.token_to_id["<pad>"])
        self.assertEqual(tokenize("BLUE EYES."), ["blue", "eyes", "."])

    def test_vocabulary_rejects_overlong_prompt(self) -> None:
        vocabulary = Vocabulary.from_training_captions(["a cartoon avatar."])
        with self.assertRaisesRegex(ValueError, "Prompt needs 83 tokens; limit is 82"):
            vocabulary.encode(" ".join(["avatar"] * 81))

    def test_vocabulary_rejects_training_caption_exceeding_capacity(self) -> None:
        with self.assertRaisesRegex(ValueError, "Training caption exceeds structured prompt capacity"):
            Vocabulary.from_training_captions([" ".join(["avatar"] * 81)])

if __name__ == "__main__":
    unittest.main()
