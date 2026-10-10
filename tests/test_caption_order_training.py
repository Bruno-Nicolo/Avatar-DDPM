"""Mixed clause order must preserve every attribute and all training RNG streams."""

from collections import Counter
import copy
import random
import unittest

import torch

from avatar_diffusion.captions import Vocabulary,caption_from_attributes
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from experiments.caption_order_training import compare_robustness,shuffle_batch


class CaptionOrderTrainingTests(unittest.TestCase):
    def test_batch_preserves_pixels_tokens_and_rng_and_repeats_after_resume(self):
        caption=caption_from_attributes({name:0 for name in ATTRIBUTE_VARIANTS})
        vocab=Vocabulary.from_training_captions([caption])
        ids,valid=(torch.from_numpy(v) for v in vocab.encode(caption))
        batch=(torch.zeros(16,3,32,32),ids.repeat(16,1),valid.repeat(16,1))
        python_state,torch_state=random.getstate(),torch.get_rng_state().clone()
        result=shuffle_batch(batch,vocab,42,16000)
        again=shuffle_batch(batch,vocab,42,16000)
        self.assertIs(result[0],batch[0])
        self.assertEqual(python_state,random.getstate())
        self.assertTrue(torch.equal(torch_state,torch.get_rng_state()))
        self.assertTrue(torch.equal(result[1],again[1]))
        self.assertTrue(torch.equal(result[2],batch[2]))
        for source,changed in zip(batch[1],result[1]):
            self.assertEqual(Counter(source.tolist()),Counter(changed.tolist()))
        count=sum(torch.equal(source,changed) for source,changed in zip(batch[1],result[1]))
        self.assertGreater(count,0)
        self.assertLess(count,16)
        self.assertFalse(torch.equal(result[1],shuffle_batch(batch,vocab,42,16001)[1]))

    def reports(self):
        rows=[{'image':name,'seed':seed,'mode':mode,'original_caption':'same',
               'order_rmse':.1,'seed_rmse':.1} for name in ('a','b')
              for seed in range(8) for mode in ('reverse','shuffle')]
        a={'rows':rows}
        b=copy.deepcopy(a)
        for row in b['rows']:
            row['order_rmse']=.05
        return a,b

    def test_paired_reduction_passes_and_small_gain_fails(self):
        a,b=self.reports()
        self.assertTrue(compare_robustness(a,b)['passed'])
        for row in b['rows']:
            row['order_rmse']=.09
        self.assertFalse(compare_robustness(a,b)['passed'])

    def test_rejects_missing_pairs_and_changed_captions(self):
        for missing in (True,False):
            a,b=self.reports()
            if missing:
                b['rows'].pop()
            else:
                b['rows'][0]['original_caption']='different'
            with self.assertRaises(ValueError):
                compare_robustness(a,b)
