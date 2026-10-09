"""Quality gains must preserve semantics without requiring a new color gain."""

from copy import deepcopy
from pathlib import Path
import unittest

from experiments import compare_selection
from experiments.compare_training_quality import decide
from test_ablation_comparison import metrics


class TrainingQualityComparisonTests(unittest.TestCase):
    def reports(self, mode='duration'):
        control = metrics()
        candidate = deepcopy(control)
        config = {'train_count': 512, 'train_source_sha256': 'same', 'optimizer': {'lr': .0002}}
        other = deepcopy(config)
        reference = {'checkpoint_sha256': 'demo', 'wrapper_sha256': compare_selection.digest(Path(compare_selection.__file__))}
        control.update(checkpoint_sha256='control', edit_reference=reference)
        candidate.update(checkpoint_sha256='candidate', edit_reference=reference, training_steps=6000, training_examples_seen=96000)
        if mode == 'demo':
            config.update(train_count=128, train_source_sha256='smaller')
            control['checkpoint_sha256'] = 'demo'
            for row in candidate['rows']:
                row['color_edit_success'] = True
        for report, cfg in ((control, config), (candidate, other)):
            report['training_config_sha256'] = compare_selection.config_hash(cfg)
        quality = {'control_checkpoint_sha256': control['checkpoint_sha256'],
                   'candidate_checkpoint_sha256': 'candidate', 'paired_95_interval': [-.03, -.01]}
        return control, candidate, config, other, quality

    def test_duration_can_improve_quality_without_another_color_gain(self):
        args = self.reports()
        result = decide(*args, 'duration')
        self.assertTrue(result['passed'])
        self.assertFalse(result['semantic_comparison']['checks']['color_semantic_improvement'])
        args[-1]['paired_95_interval'] = [-.01, .001]
        self.assertFalse(decide(*args, 'duration')['passed'])

    def test_quality_does_not_excuse_semantic_or_diversity_regression(self):
        for field in ('color_edit_preserves_shape', 'original_color_correct', 'seed_change_rmse'):
            args = self.reports()
            for row in args[1]['rows']:
                row[field] = [False, False] if field == 'original_color_correct' else 0
            self.assertFalse(decide(*args, 'duration')['passed'])

    def test_demo_requires_color_improvement_and_quality_noninferiority(self):
        args = self.reports('demo')
        args[-1]['paired_95_interval'] = [-.01, .009]
        self.assertTrue(decide(*args, 'demo')['passed'])
        args[-1]['paired_95_interval'][1] = .011
        self.assertFalse(decide(*args, 'demo')['passed'])

    def test_different_configs_checkpoints_and_requests_are_rejected(self):
        for change in ('config', 'checkpoint', 'caption'):
            args = self.reports()
            if change == 'config':
                args[3]['optimizer']['lr'] = .01
                args[1]['training_config_sha256'] = compare_selection.config_hash(args[3])
            elif change == 'checkpoint':
                args[-1]['candidate_checkpoint_sha256'] = 'different'
            else:
                args[1]['rows'][0]['captions'][0] = 'different'
            with self.assertRaises(ValueError):
                decide(*args, 'duration')
