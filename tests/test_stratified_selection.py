"""Stratified train selection preserves split boundaries and epoch resume."""

import json
from pathlib import Path
import tempfile
import unittest

from avatar_diffusion.dataset import AvatarDataset
from experiments.stratified_selection import select


class SelectionTests(unittest.TestCase):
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
