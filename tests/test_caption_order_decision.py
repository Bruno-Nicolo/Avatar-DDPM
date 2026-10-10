"""Order stability cannot excuse worse semantics, diversity, or image quality."""

from copy import deepcopy
import unittest

from experiments.compare_caption_order import decide
from experiments.compare_selection import config_hash
from test_ablation_comparison import metrics


class CaptionOrderDecisionTests(unittest.TestCase):
    def evidence(self):
        config={'train_count':512}
        a=metrics()
        a.update(checkpoint_sha256='a',training_steps=18000,training_examples_seen=288000,
                 training_config_sha256=config_hash(config),edit_reference={'fixed':'demo'})
        b=deepcopy(a)
        b['checkpoint_sha256']='b'
        order={'checkpoint_sha256':'a','rows':[
            {'image':name,'seed':seed,'mode':mode,'original_caption':'same','order_rmse':.1}
            for name in ('x','y') for seed in range(8) for mode in ('reverse','shuffle')]}
        changed=deepcopy(order)
        changed['checkpoint_sha256']='b'
        for row in changed['rows']:
            row['order_rmse']=.05
        quality={'control_checkpoint_sha256':'a','candidate_checkpoint_sha256':'b',
                 'paired_95_interval':[-.02,0.]}
        return a,b,config,deepcopy(config),order,changed,quality

    def test_robustness_gain_can_pass_without_another_color_gain(self):
        result=decide(*self.evidence())
        self.assertTrue(result['passed'])
        self.assertFalse(result['semantic_comparison']['checks']['color_semantic_improvement'])

    def test_quality_and_semantic_regressions_fail_despite_stability(self):
        for field in ('quality','color_edit_success','original_color_correct','seed_change_rmse'):
            args=self.evidence()
            if field=='quality':
                args[-1]['paired_95_interval'][1]=.02
            else:
                for row in args[1]['rows']:
                    row[field]=[False,False] if field=='original_color_correct' else 0
                if field=='color_edit_success':
                    for row in args[0]['rows']:
                        row[field]=True
            self.assertFalse(decide(*args)['passed'])

    def test_wrong_weights_or_training_configs_are_rejected(self):
        for field in ('weights','config','steps'):
            args=self.evidence()
            if field=='weights':
                args[5]['checkpoint_sha256']='other'
            elif field=='config':
                args[3]['train_count']=128
            else:
                args[1]['training_steps']=19000
            with self.assertRaises(ValueError):
                decide(*args)
