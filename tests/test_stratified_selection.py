"""Stratified train selection preserves split boundaries and epoch resume."""

import json
from pathlib import Path
import tempfile
import unittest

from avatar_diffusion.dataset import AvatarDataset
from experiments.stratified_selection import select


class SelectionTests(unittest.TestCase):
    def test_builder_never_opens_heldout_metadata(self):
        from avatar_diffusion.data import ATTRIBUTE_VARIANTS
        from experiments.stratified_selection import build
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for index in range(2):
                name = f'train-{index}.png'
                records.append({'image': name, 'split': 'train'})
                (root / name).with_suffix('.csv').write_text('\n'.join(
                    f'{field},{index if field == "face_color" else 0},{count}'
                    for field, count in ATTRIBUTE_VARIANTS.items()))
            for split in ('validation', 'test', 'compositional_ood'):
                records.append({'image': f'unread-{split}.png', 'split': split})
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'records': records}))
            result = build(manifest, root, 2, 42)
            self.assertEqual(result['images'], ['train-0.png', 'train-1.png'])
            self.assertEqual(result['selected_pairs'], 2)

    def test_pair_coverage_balance_and_determinism(self):
        groups = {(color, shape): [f'{color}-{shape}-{i}.png' for i in range(20)]
                  for color in range(11) for shape in range(7) if (color, shape) not in ((0, 4), (4, 6))}
        chosen = select(groups, 512, 42)
        self.assertEqual(chosen, select(dict(reversed(list(groups.items()))), 512, 42))
        self.assertNotEqual(chosen, select(groups, 512, 43))
        self.assertEqual(len(set(chosen)), 512)
        counts = [len(set(names) & set(chosen)) for names in groups.values()]
        self.assertEqual(set(counts), {6, 7})
        with self.assertRaises(ValueError):
            select(groups, 74, 42)

    def test_selection_rejects_heldout_duplicates_and_ambiguous_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'preprocessing': {'image_size': 32}, 'records': [
                {'image': 'a.png', 'split': 'train'}, {'image': 'b.png', 'split': 'train'},
                {'image': 'v.png', 'split': 'validation'}, {'image': 't.png', 'split': 'test'}]}))
            self.assertEqual(AvatarDataset(manifest, root, 'train', selection=['b.png']).names, ['b.png'])
            for selection in ([], ['a.png', 'a.png'], ['v.png'], ['t.png'], ['missing.png']):
                with self.assertRaises(ValueError):
                    AvatarDataset(manifest, root, 'train', selection=selection)
            with self.assertRaises(ValueError):
                AvatarDataset(manifest, root, 'train', 1, selection=['a.png'])
            with self.assertRaises(ValueError):
                AvatarDataset(manifest, root, 'validation', selection=['v.png'])


class SelectionComparisonTests(unittest.TestCase):
    def reports(self):
        from copy import deepcopy
        from test_ablation_comparison import metrics
        from experiments.compare_selection import config_hash, digest
        control = metrics()
        candidate = deepcopy(control)
        a = {'train_count': 128, 'train_source_sha256': 'a', 'optimizer': {'lr': .0002}}
        b = deepcopy(a)
        b.update(train_count=512, train_source_sha256='b')
        for report, config in ((control, a), (candidate, b)):
            report['training_config_sha256'] = config_hash(config)
            for row in report['rows']:
                row['captions'] = ['original', 'color', 'shape']
        control['checkpoint_sha256'] = 'control'
        candidate['checkpoint_sha256'] = 'candidate'
        candidate['edit_reference'] = {'checkpoint_sha256': 'control',
                                     'wrapper_sha256': digest(Path('experiments/compare_selection.py'))}
        return control, candidate, a, b

    def test_only_selection_config_change_is_allowed(self):
        from experiments.compare_selection import compare_reports, config_hash
        a, b, ca, cb = self.reports()
        result = compare_reports(a, b, ca, cb)
        self.assertEqual(result['training_selection']['candidate_count'], 512)
        self.assertFalse(result['pilot_passed'])
        cb['optimizer']['lr'] = .001
        b['training_config_sha256'] = config_hash(cb)
        with self.assertRaisesRegex(ValueError, 'only train'):
            compare_reports(a, b, ca, cb)

    def test_changed_captions_reference_and_unbound_config_are_rejected(self):
        from experiments.compare_selection import compare_reports
        for change in ('caption', 'reference', 'config'):
            a, b, ca, cb = self.reports()
            if change == 'caption':
                b['rows'][0]['captions'][0] = 'different'
            elif change == 'reference':
                b['edit_reference']['checkpoint_sha256'] = 'wrong'
            else:
                b['training_config_sha256'] = 'wrong'
            with self.assertRaises(ValueError):
                compare_reports(a, b, ca, cb)
