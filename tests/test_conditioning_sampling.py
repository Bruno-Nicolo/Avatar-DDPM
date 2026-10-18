"""Balanced image exposure and exact sampler-cursor continuation."""
import unittest
import torch
from avatar_diffusion.training_sampling import CellBalancedBatchSampler, conditioning_sampling_weights
from avatar_diffusion.attribute_conditioning import FIELDS, LABELS


class ConditioningSamplingTests(unittest.TestCase):
    def test_each_observed_cell_has_equal_total_sampling_weight(self):
        targets = torch.zeros(6, len(FIELDS), dtype=torch.long)
        targets[:3, FIELDS.index('facial_hair')] = LABELS['facial_hair'].index('no facial hair')
        targets[3:, FIELDS.index('hair')] = 1
        targets[5, FIELDS.index('face_shape')] = 1
        targets[5, FIELDS.index('facial_hair')] = LABELS['facial_hair'].index('no facial hair')
        weights, metadata = conditioning_sampling_weights(targets)
        self.assertAlmostEqual(float(weights[:3].sum()), 1.)
        self.assertAlmostEqual(float(weights[3:5].sum()), 1.)
        self.assertAlmostEqual(float(weights[5]), 1.)
        self.assertEqual(metadata['cell_counts'], [[0, 0, 0, 3], [0, 1, 1, 2], [1, 1, 0, 1]])
        self.assertTrue(metadata['replacement'])
        targets[0, FIELDS.index('hair')] = -1
        with self.assertRaisesRegex(ValueError, 'complete'):
            conditioning_sampling_weights(targets)

    def test_cursor_replay_and_distribution_mismatch_rejection(self):
        weights = torch.tensor([1/9] * 9 + [1.], dtype=torch.float64)
        sampler = CellBalancedBatchSampler(10, 3, 42, weights=weights)
        iterator = iter(sampler)
        next(iterator);sampler.advance()
        next(iterator);sampler.advance()
        state = sampler.state_dict()
        restored = CellBalancedBatchSampler(10, 3, 42, weights=weights)
        restored.load_state_dict(state)
        self.assertEqual(list(iterator), list(restored))
        for wrong in (CellBalancedBatchSampler(10, 3, 42, weights=torch.ones(10)),):
            with self.assertRaisesRegex(ValueError, 'distribution'):
                wrong.load_state_dict(state)
        with self.assertRaisesRegex(ValueError, 'distribution'):
            restored.load_state_dict({'epoch': 0, 'next_batch': 0})

    def test_minority_images_receive_balanced_exposure(self):
        sampler = CellBalancedBatchSampler(10, 3, 42, weights=torch.tensor([1/9] * 9 + [1.]))
        drawn = []
        for _ in range(100):
            for batch in sampler:
                drawn.extend(batch)
                sampler.advance()
        self.assertEqual(len(drawn), 1000)
        self.assertTrue(.45 <= drawn.count(9)/1000 <= .55)
        self.assertEqual(sampler.state_dict()['epoch'], 100)
