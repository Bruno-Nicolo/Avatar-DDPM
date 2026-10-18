"""Verify the declared short test covers balanced targets without scoring omitted attributes."""
import unittest
from collections import Counter
from experiments.evaluate_short_practical_conditioning import requests, summarize, FIELDS

class ShortPracticalTests(unittest.TestCase):
    def test_target_coverage_and_no_invisible_hair_color(self):
        cases=requests()
        self.assertEqual(len(cases),32)
        self.assertEqual(len({c['prompt'] for c in cases}),32)
        for field in FIELDS:
            self.assertEqual(sum(field in c['targets'] for c in cases),16)
        for field in ('facial_hair','glasses'):
            self.assertEqual(Counter(c['targets'][field] for c in cases if field in c['targets']),{'present':8,'absent':8})
        self.assertEqual(Counter(c['targets']['hair'] for c in cases if 'hair' in c['targets']),{'long':6,'short':6,'absent':4})
        for case in cases:
            self.assertEqual(len(case['targets']),3)
            self.assertFalse(case['targets'].get('hair')=='absent' and 'hair_color' in case['targets'])
            self.assertNotIn('curly',case['prompt'])

    def test_summary_scores_only_requested_fields_and_seeds(self):
        rows=[]
        for case in requests():
            for seed in (0,1,7,42):
                rows.append(dict(case=case['index'],group=case['group'],targets=case['targets'],seed=seed,
                                 correct={f:not(f=='hair' and seed==42) for f in case['targets']}))
        result=summarize(rows)
        for field in FIELDS:
            self.assertEqual(result[field]['total'],64)
            self.assertEqual(result[field]['accuracy'],.75 if field=='hair' else 1.)
            self.assertEqual(sum(c['total'] for c in result[field]['by_target'].values()),64)

if __name__=='__main__':unittest.main()
