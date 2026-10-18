"""Exact classifier continuation includes Dropout RNG and the learning-rate scheduler."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from avatar_diffusion.attribute_conditioning import FIELDS, LABELS
from avatar_diffusion.reproducibility import configure
from experiments import local_attribute_conditioning as experiment


class ToyData:
    def __init__(self, images):
        self._cached_images = images
        self.names = [f"image-{index:03d}.png" for index in range(len(images))]

    def __len__(self):
        return len(self.names)

    def cache_images(self):
        pass


class SemanticClassifierTrainingTests(unittest.TestCase):
    def test_train_calibration_changes_statistics_without_rng_or_weight_changes(self):
        from avatar_diffusion.attribute_conditioning import SemanticProbe
        configure(42, 4)
        model = SemanticProbe().train()
        images = torch.randn(8, 3, 32, 32) + .7
        before = {name: value.clone() for name,value in model.named_parameters()}
        expected_mean = model.features[0](images).mean(dim=(0, 2, 3))
        rng = torch.get_rng_state().clone()
        experiment.calibrate_batchnorm(model, images, 4)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertFalse(model.training)
        self.assertTrue(all(not layer.training for layer in model.modules()))
        torch.testing.assert_close(model.features[1].running_mean, expected_mean)
        self.assertEqual(model.features[1].num_batches_tracked.item(), 2)
        for name,value in model.named_parameters():
            self.assertTrue(torch.equal(value, before[name]), name)

    def test_interrupted_classifier_matches_continuous_weights_optimizer_and_schedule(self):
        configure(42, 4)
        data = ToyData(torch.randn(64, 3, 32, 32))
        original_pixels = data._cached_images.clone()
        labels = torch.stack([torch.arange(64) % len(LABELS[field]) for field in FIELDS], dim=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "manifest.json").write_text('{}')
            (root / "protocol.json").write_text('{}')
            settings = {'epochs': 3, 'batch': 16, 'learning_rate': .0003,
                        'weight_decay': .01, 'final_learning_rate': .00003}
            protocol = {'classifier_training': settings, 'manifest': 'manifest.json',
                        'classifier_train_fingerprint': 'fixture',
                        'teacher_gates': {field: {'accuracy': .85, 'macro_recall': .75} for field in FIELDS}}
            full, interrupted = root / 'full', root / 'interrupted'
            full.mkdir(); interrupted.mkdir()
            with patch.object(experiment, 'ROOT', root), patch.object(experiment, 'PROTOCOL', root / 'protocol.json'), \
                    patch.object(experiment, 'targets_for', return_value=labels):
                with patch.object(experiment, 'RUN', full), patch.object(experiment, 'status'):
                    experiment.train_probe('teacher', 314159, data, data, protocol, torch.device('cpu'))
                self.assertTrue(torch.equal(data._cached_images, original_pixels))

                def stop_after_first_epoch(stage, **details):
                    if details['epoch'] == 1:
                        raise RuntimeError('simulated interruption')

                with patch.object(experiment, 'RUN', interrupted), patch.object(experiment, 'status', side_effect=stop_after_first_epoch):
                    with self.assertRaisesRegex(RuntimeError, 'simulated interruption'):
                        experiment.train_probe('teacher', 314159, data, data, protocol, torch.device('cpu'))
                torch.randn(19)
                with patch.object(experiment, 'RUN', interrupted), patch.object(experiment, 'status'):
                    experiment.train_probe('teacher', 314159, data, data, protocol, torch.device('cpu'))
            a, b = [torch.load(path / 'teacher/checkpoint.pt', weights_only=True) for path in (full, interrupted)]
            self.assertEqual(a['history'], b['history'])
            self.assertEqual(a['scheduler'], b['scheduler'])
            self.assertEqual(a['optimizer']['param_groups'], b['optimizer']['param_groups'])
            for name in a['model']:
                self.assertTrue(torch.equal(a['model'][name], b['model'][name]), name)
            for index, state in a['optimizer']['state'].items():
                for name, value in state.items():
                    self.assertTrue(torch.equal(value, b['optimizer']['state'][index][name]))
            self.assertTrue(torch.equal(a['rng']['torch_cpu'], b['rng']['torch_cpu']))
            self.assertTrue(torch.equal(a['rng']['training_generator'], b['rng']['training_generator']))
