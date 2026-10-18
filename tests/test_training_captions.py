"""Partial training text must carry exactly its visible semantic constraints."""
import unittest
import torch
from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.training_captions import training_example, augment_batch
from avatar_diffusion.attribute_conditioning import FIELDS, LABELS

class TrainingCaptionTests(unittest.TestCase):
    def setUp(self):
        self.attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
        self.attrs['hair'] = ATTRIBUTE_LABELS['hair'].index('long tight curls')
        self.attrs['facial_hair'] = ATTRIBUTE_LABELS['facial_hair'].index('a full beard')
        self.vocab = Vocabulary.from_training_captions([caption_from_attributes(self.attrs),
            caption_from_attributes({field: count-1 for field,count in ATTRIBUTE_VARIANTS.items()}),
            caption_from_attributes(dict(self.attrs, hair=ATTRIBUTE_LABELS['hair'].index('short curly hair')))])

    def test_generic_beard_is_presence_not_a_specific_style(self):
        text, targets, presence = training_example(self.attrs, ['face_shape','facial_hair','hair'], True, True)
        self.assertIn('with facial hair', text)
        self.assertIn('long curly hair', text)
        self.assertEqual(targets[FIELDS.index('facial_hair')], -1)
        self.assertEqual(presence['facial_hair'], 1)
        self.assertEqual(targets[FIELDS.index('face_color')], -1)
        self.assertGreaterEqual(targets[FIELDS.index('hair')], 0)

    def test_absence_never_becomes_positive(self):
        self.attrs['facial_hair'] = ATTRIBUTE_LABELS['facial_hair'].index('no facial hair')
        text, targets, presence = training_example(self.attrs, ['facial_hair'], True, True)
        self.assertIn('no facial hair', text)
        self.assertEqual(presence['facial_hair'], -1)
        self.assertEqual(targets[FIELDS.index('facial_hair')], LABELS['facial_hair'].index('no facial hair'))

    def test_covered_schedule_has_all_alias_mixes_and_balances_visible_fields(self):
        ids, mask = [torch.from_numpy(x) for x in self.vocab.encode(caption_from_attributes(self.attrs))]
        pixels = torch.randn(1, 3, 32, 32)
        batch = (pixels, ids[None], mask[None])
        lookup = {tuple(ids.tolist()): self.attrs}
        outputs, complete, partial_counts = set(), 0, dict.fromkeys(FIELDS, 0)
        for epoch in range(16):
            new, targets, presence = augment_batch(batch, self.vocab, lookup, 42, epoch,
                                                  policy="covered", batches_per_epoch=1)
            self.assertIs(new[0], pixels)
            if torch.equal(new[1][0], ids):
                complete += 1
            else:
                outputs.add(tuple(new[1][0].tolist()))
                for field in FIELDS:
                    if targets[0, FIELDS.index(field)] >= 0 or (
                            field == 'facial_hair' and presence[field][0] >= 0):
                        partial_counts[field] += 1
        self.assertEqual(complete, 8)
        self.assertEqual(set(partial_counts.values()), {4})
        for hair in (False, True):
            for beard in (False, True):
                text, _, _ = training_example(self.attrs, ['face_shape', 'facial_hair', 'hair'], hair, beard)
                self.assertIn(tuple(self.vocab.encode(text)[0].tolist()), outputs)

    def test_covered_bald_captions_never_request_invisible_hair_color(self):
        attrs = dict(self.attrs, hair=0)
        vocab = Vocabulary.from_training_captions([caption_from_attributes(attrs),caption_from_attributes(self.attrs),
            caption_from_attributes(dict(attrs, facial_hair=ATTRIBUTE_LABELS['facial_hair'].index('no facial hair')))])
        ids, mask = [torch.from_numpy(x) for x in vocab.encode(caption_from_attributes(attrs))]
        for epoch in range(16):
            _, targets, _ = augment_batch((None, ids[None], mask[None]), vocab,
                {tuple(ids.tolist()):attrs}, 42, epoch, policy="covered", batches_per_epoch=1)
            self.assertEqual(int(targets[0, FIELDS.index('hair_color')]), -1)

    def test_batch_augmentation_is_step_local_and_preserves_pixels(self):
        ids,mask = [torch.from_numpy(x) for x in self.vocab.encode(caption_from_attributes(self.attrs))]
        pixels = torch.randn(3,3,32,32)
        batch = (pixels,ids.expand(3,-1),mask.expand(3,-1))
        lookup = {tuple(ids.tolist()): self.attrs}
        state = torch.get_rng_state().clone()
        left = augment_batch(batch,self.vocab,lookup,42,8)
        torch.rand(9)
        right = augment_batch(batch,self.vocab,lookup,42,8)
        for a,b in zip(left[0],right[0]): self.assertTrue(torch.equal(a,b))
        self.assertTrue(left[0][0] is pixels)
        self.assertTrue(torch.equal(left[1],right[1]))
        torch.set_rng_state(state)
        augment_batch(batch,self.vocab,lookup,42,8)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

if __name__ == '__main__': unittest.main()
