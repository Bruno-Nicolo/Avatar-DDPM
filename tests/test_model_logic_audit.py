"""Catch pixel leakage even when source PNGs and record IDs differ."""

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from experiments.audit_model_logic import audit_pixels


class ModelLogicAuditTests(unittest.TestCase):
    def test_processed_duplicates_are_detected_without_opening_test_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoint.pt'
            torch.save({'training_images': ['train.png']}, checkpoint)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'records': [
                {'image': 'train.png', 'split': 'train'},
                {'image': 'val.png', 'split': 'validation'},
                {'image': 'unread-test.png', 'split': 'test'},
                {'image': 'unread-ood.png', 'split': 'compositional_ood'}]}))
            Image.new('RGB', (32, 32), 'red').save(root / 'train.png')
            Image.new('RGB', (64, 64), 'blue').save(root / 'val.png')
            result = audit_pixels([checkpoint], manifest, root)
            self.assertEqual(result['cross_split_duplicate_groups'], [])
            # Different files and sizes become identical under production preprocessing.
            Image.new('RGB', (64, 64), 'red').save(root / 'val.png')
            self.assertNotEqual((root / 'train.png').read_bytes(), (root / 'val.png').read_bytes())
            with self.assertRaisesRegex(AssertionError, 'train.png'):
                audit_pixels([checkpoint], manifest, root)
