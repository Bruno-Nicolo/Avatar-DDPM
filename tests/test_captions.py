"""Checks that text fitting respects the training boundary."""

import unittest

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import CAPTION_STYLES, Vocabulary, caption_from_attributes, caption_max_length, tokenize
from avatar_diffusion.data import ATTRIBUTE_VARIANTS


class CaptionTests(unittest.TestCase):
    def test_caption_contains_every_attribute_in_fixed_order(self) -> None:
        attributes = {name: 0 for name in reversed(ATTRIBUTE_VARIANTS)}
        caption = caption_from_attributes(attributes)
        self.assertTrue(caption.startswith("a cartoon avatar with a short chin, inward angled eyes"))
        self.assertEqual(caption.count(", "), 17)
        self.assertFalse(any(character.isdigit() for character in caption))
        self.assertEqual(caption, caption_from_attributes(dict(reversed(list(attributes.items())))))

    def test_face_pair_captions_recombine_training_words(self) -> None:
        def caption(color, shape):
            attributes = {name: 0 for name in ATTRIBUTE_VARIANTS}
            attributes["face_color"], attributes["face_shape"] = color, shape
            return caption_from_attributes(attributes, ("face_color", "face_shape"))

        training = [caption(0, 0), caption(4, 0), caption(4, 4), caption(0, 6)]
        vocabulary = Vocabulary.from_training_captions(training, fields=CAPTION_STYLES["face-pair"])
        heldout = caption(0, 4)
        self.assertEqual(heldout, "a cartoon avatar with deep brown skin, an angular face.")
        ids, mask = vocabulary.encode(heldout)
        self.assertEqual(mask.sum(), 14)
        self.assertNotIn(vocabulary.token_to_id["<unk>"], ids[mask])
        self.assertNotIn("chin", heldout)

    def test_face_pair_hair_captions_share_group_phrase(self) -> None:
        attrs = {name: 0 for name in ATTRIBUTE_VARIANTS}
        attrs.update(face_color=6, face_shape=0, hair=68)
        first = caption_from_attributes(attrs, CAPTION_STYLES["face-pair-hair"])
        attrs["hair"] = 102
        self.assertEqual(first, caption_from_attributes(attrs, CAPTION_STYLES["face-pair-hair"]))
        self.assertIn("hair in a high bun", first)
        attrs["face_shape"] = 5
        self.assertNotEqual(first, caption_from_attributes(attrs, CAPTION_STYLES["face-pair-hair"]))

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
            vocabulary.encode(" ".join(["avatar"] * 80) + ".")

    def test_unseen_longest_caption_fits_each_schema_without_learning_its_words(self) -> None:
        shortest = {name: min(range(len(labels)), key=lambda i: len(tokenize(labels[i])))
                    for name, labels in ATTRIBUTE_LABELS.items()}
        longest = {name: max(range(len(labels)), key=lambda i: len(tokenize(labels[i])))
                   for name, labels in ATTRIBUTE_LABELS.items()}
        for style, capacity in (("full", 82), ("face-pair", 15), ("face-pair-hair", 21)):
            with self.subTest(style=style):
                fields = CAPTION_STYLES[style]
                training = caption_from_attributes(shortest, fields)
                vocabulary = Vocabulary.from_training_captions([training], fields)
                self.assertEqual(vocabulary.max_length, capacity)
                self.assertEqual(caption_max_length(fields), capacity)
                self.assertEqual(set(vocabulary.tokens[4:]), set(tokenize(training)))
                ids, valid = vocabulary.encode(caption_from_attributes(longest, fields))
                self.assertEqual(int(valid.sum()), capacity)
                self.assertEqual(ids[-1], vocabulary.token_to_id["<eos>"])

    def test_training_caption_over_schema_capacity_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "exceeds the caption schema capacity"):
            Vocabulary.from_training_captions([" ".join(["avatar"] * 81)])

if __name__ == "__main__":
    unittest.main()
