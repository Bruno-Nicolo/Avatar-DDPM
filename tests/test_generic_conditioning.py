"""Generic requests constrain the visible group, without choosing a fine style."""
import unittest
import torch
from avatar_diffusion.attribute_conditioning import FIELDS,LABELS,semantic_cross_entropy

class GenericConditioningTests(unittest.TestCase):
    def test_generic_long_accepts_any_long_style(self):
        logits=torch.full((1,len(LABELS['hair'])),-20.,requires_grad=True)
        with torch.no_grad():
            for label in ('long straight hair','long wavy hair'):
                logits[0,LABELS['hair'].index(label)]=20.
        targets=torch.full((1,len(FIELDS)),-1,dtype=torch.long)
        # Declared coarse hair labels are absent, short, long, other.
        loss=semantic_cross_entropy(logits,targets,'hair',{'hair':torch.tensor([2])})
        self.assertLess(float(loss.detach().sum()),1e-6)
        loss.sum().backward();self.assertLess(float(logits.grad.abs().max()),1e-6)

    def test_generic_glasses_accept_any_visible_style(self):
        logits=torch.full((1,len(LABELS['glasses'])),-20.,requires_grad=True)
        with torch.no_grad():logits[0,LABELS['glasses'].index('heart shaped sunglasses')]=20.
        targets=torch.full((1,len(FIELDS)),-1,dtype=torch.long)
        loss=semantic_cross_entropy(logits,targets,'glasses',{'glasses':torch.tensor([1])})
        self.assertLess(float(loss.detach().sum()),1e-6)
        with torch.no_grad():
            logits.fill_(-20.);logits[0,LABELS['glasses'].index('no glasses')]=20.
        self.assertGreater(float(semantic_cross_entropy(logits,targets,'glasses',{'glasses':torch.tensor([1])}).detach().sum()),20.)

    def test_fine_and_coarse_cannot_both_supervise_same_row(self):
        targets=torch.full((1,len(FIELDS)),-1,dtype=torch.long)
        targets[0,FIELDS.index('hair')]=LABELS['hair'].index('long straight hair')
        with self.assertRaises(ValueError):
            semantic_cross_entropy(torch.zeros(1,len(LABELS['hair'])),targets,'hair',{'hair':torch.tensor([2])})


class PracticalCaptionTests(unittest.TestCase):
    def setUp(self):
        from avatar_diffusion.data import ATTRIBUTE_VARIANTS
        from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
        from avatar_diffusion.captions import Vocabulary,caption_from_attributes
        self.attrs={f:0 for f in ATTRIBUTE_VARIANTS}
        self.attrs['hair']=6
        self.attrs['facial_hair']=2
        self.attrs['glasses']=10
        self.vocab=Vocabulary.from_training_captions([caption_from_attributes(self.attrs),
            caption_from_attributes(dict(self.attrs,facial_hair=14))])

    def test_generic_caption_masks_fine_styles_and_omitted_attributes(self):
        from avatar_diffusion.training_captions import practical_example
        text,fine,coarse=practical_example(self.attrs,['hair','facial_hair','glasses'])
        self.assertEqual(text,'a cartoon avatar with long hair, with facial hair, with glasses.')
        self.assertEqual(fine,[-1]*len(FIELDS))
        self.assertEqual(coarse,{'hair':2,'facial_hair':1,'glasses':1})

    def test_bald_and_ambiguous_lengths_are_not_relabelled(self):
        from avatar_diffusion.training_captions import practical_example
        text,fine,coarse=practical_example(dict(self.attrs,hair=0),['hair','hair_color'])
        self.assertEqual(text,'a cartoon avatar with a bald head.')
        self.assertEqual(fine[FIELDS.index('hair')],LABELS['hair'].index('a bald head'))
        self.assertEqual(fine[FIELDS.index('hair_color')],-1)
        self.assertEqual(coarse['hair'],-1)
        from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
        text,fine,coarse=practical_example(dict(self.attrs,hair=ATTRIBUTE_LABELS['hair'].index('a straight bob')),['hair'])
        self.assertIn('a straight bob',text);self.assertGreaterEqual(fine[FIELDS.index('hair')],0);self.assertEqual(coarse['hair'],-1)

    def test_variable_subsets_are_reproducible_and_hold_out_four_clauses(self):
        from avatar_diffusion.training_captions import augment_batch
        from avatar_diffusion.captions import caption_from_attributes
        ids,mask=[torch.from_numpy(v) for v in self.vocab.encode(caption_from_attributes(self.attrs))]
        pixels=torch.randn(1,3,32,32);batch=(pixels,ids[None],mask[None]);lookup={tuple(ids.tolist()):self.attrs}
        sizes=set();complete=0;state=torch.get_rng_state().clone()
        for step in range(160):
            result,fine,coarse=augment_batch(batch,self.vocab,lookup,42,step,policy='practical',batches_per_epoch=10)
            self.assertIs(result[0],pixels)
            if torch.equal(result[1][0],ids):complete+=1
            else:
                sizes.add(int((fine>=0).sum())+sum(int((v>=0).sum()) for v in coarse.values()))
            for f,v in coarse.items():self.assertFalse(((v>=0)&(fine[:,FIELDS.index(f)]>=0)).any())
        self.assertEqual(sizes,{1,2,3,5,6});self.assertEqual(complete,80)
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    def test_coarse_label_map_matches_previously_validated_evaluator(self):
        from avatar_diffusion.attribute_conditioning import COARSE_LABELS,COARSE_CLASS_IDS
        from experiments.evaluate_practical_conditioning import groups
        for field,mapping in COARSE_CLASS_IDS.items():
            self.assertEqual(tuple(COARSE_LABELS[field][i] for i in mapping),groups(field))

class ConfirmationPanelTests(unittest.TestCase):
    def test_new_panel_has_four_requests_and_balanced_visible_length(self):
        from experiments.generic_caption_conditioning import confirmation_requests
        from collections import Counter
        cases=confirmation_requests()
        self.assertEqual(len(cases),24)
        self.assertEqual(len({c['prompt'] for c in cases}),24)
        self.assertTrue(all(len(c['targets'])==4 for c in cases))
        for field in FIELDS:self.assertEqual(sum(field in c['targets'] for c in cases),16)
        for field in ('hair','facial_hair','glasses'):
            self.assertEqual(sorted(Counter(c['targets'][field] for c in cases if field in c['targets']).values()),[8,8])
        self.assertTrue(all('with with ' not in c['prompt'] for c in cases))

if __name__=='__main__':unittest.main()
