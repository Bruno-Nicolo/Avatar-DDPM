"""Reject unmatched requests and incomplete label-hidden review ratings."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from experiments.review_shape_edits import paired_rows
from experiments.summarize_shape_review import summarize


class ShapeEditReviewTests(unittest.TestCase):
    def report(self):
        return {'split': 'validation', 'attribute_probe_sha256': 'probe',
                'manifest_sha256': 'manifest', 'rows': [
                    {'image': 'avatar.png', 'seed': seed, 'next_seed': (seed+1)%8,
                     'captions': ['original','color','shape'], 'requested': {'face_shape': 1},
                     'edited_color': 2, 'edited_shape': 3} for seed in range(8)]}

    def test_selects_prespecified_seeds_only(self):
        report = self.report()
        self.assertEqual(paired_rows(report, copy.deepcopy(report)), [0,1])

    def test_rejects_different_actual_requests(self):
        for field, changed in [('captions', ['changed','color','shape']),
                               ('seed', 9), ('image', 'other.png')]:
            a, b = self.report(), self.report()
            b['rows'][0][field] = changed
            with self.assertRaises(ValueError):
                paired_rows(a,b)

    def test_rejects_missing_seed_and_duplicates(self):
        for mode in ('missing', 'duplicate'):
            report = self.report()
            if mode == 'missing':
                report['rows'].pop(0)
            else:
                report['rows'].append(copy.deepcopy(report['rows'][0]))
            with self.assertRaises(ValueError):
                paired_rows(report,copy.deepcopy(report))

    def test_rejects_wrong_split_or_binding(self):
        for field, value in [('split','test'), ('attribute_probe_sha256','other'),
                              ('manifest_sha256','other')]:
            a,b = self.report(),self.report()
            b[field] = value
            with self.assertRaises(ValueError):
                paired_rows(a,b)

    def test_complete_ratings_keep_uncertainty_and_do_not_promote(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            protocol={'labels':['same','different','uncertain'], 'reviewer':'test',
                      'models':['a','b'], 'limitations':[]}
            key=[{'case':1,'kind':'edit','arm':0}, {'case':2,'kind':'edit','arm':1}]
            for name,data in [('protocol.json',protocol),('key.json',key)]:
                (directory/name).write_text(json.dumps(data))
            ratings=directory/'ratings.json'
            ratings.write_text(json.dumps([{'case':1,'rating':'same'}, {'case':2,'rating':'uncertain'}]))
            result=summarize(directory,ratings)
            self.assertEqual(result['groups']['edit_1']['uncertain'],1)
            self.assertFalse(result['promotion'])
            for bad in ([{'case':1,'rating':'same'}],
                        [{'case':1,'rating':'same'},{'case':1,'rating':'same'}],
                        [{'case':1,'rating':'same'},{'case':2,'rating':'invalid'}]):
                ratings.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    summarize(directory,ratings)
