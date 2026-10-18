"""Check the coarse evaluation's probability aggregation and legal paired prompts."""
import json
from pathlib import Path
import unittest
import torch
from experiments.evaluate_practical_conditioning import groups, predict, prepare_cases, FIELDS, ROOT
from avatar_diffusion.attribute_conditioning import LABELS

class PracticalConditioningTests(unittest.TestCase):
    def test_binary_presence_uses_total_mass_not_most_likely_style(self):
        for field, absent in [('facial_hair','no facial hair'),('glasses','no glasses')]:
            probabilities=torch.full((1,len(LABELS[field])),.6/(len(LABELS[field])-1))
            probabilities[0,LABELS[field].index(absent)]=.4
            self.assertEqual(probabilities.argmax(-1).item(),LABELS[field].index(absent))
            self.assertEqual(predict({field:probabilities.log()},field),['present'])

    def test_ambiguous_lengths_are_not_forced_into_requested_classes(self):
        mapping=groups('hair')
        self.assertEqual(mapping[LABELS['hair'].index('a straight bob')],'other')
        self.assertEqual(mapping[LABELS['hair'].index('medium length curly hair')],'other')
        logits=torch.full((1,len(mapping)),-100.)
        logits[0,LABELS['hair'].index('a straight bob')]=0
        self.assertEqual(predict({'hair':logits},'hair'),['other'])

    def test_actual_paired_edits_change_only_the_declared_attribute(self):
        manifest=json.loads((ROOT/'data/prepared/manifest.json').read_text())
        requests=prepare_cases(manifest,ROOT/'data/raw/cartoonset10k',[0,1,7,42],32,20261018)
        self.assertEqual(len({r['image'] for r in requests}),32)
        forbidden={tuple(x) for x in manifest['split']['heldout_pairs']}
        validation={r['image'] for r in manifest['records'] if r['split']=='validation'}
        for request in requests:
            self.assertIn(request['image'],validation)
            for field in FIELDS:
                edited=request['edits'][field]['attributes']
                self.assertEqual([f for f in edited if edited[f]!=request['attributes'][f]],[field])
                self.assertNotIn(tuple(edited[f] for f in manifest['split']['heldout_attributes']),forbidden)

if __name__=='__main__':unittest.main()
