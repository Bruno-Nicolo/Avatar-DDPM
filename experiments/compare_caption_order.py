"""Apply the predeclared order-robustness pilot gates to matched final checkpoints."""

import argparse
import json
from pathlib import Path

from experiments.caption_order import digest
from experiments.caption_order_training import compare_robustness
from experiments.compare_ablation import compare
from experiments.compare_selection import config_hash


def decide(control,candidate,control_config,candidate_config,control_order,candidate_order,quality):
    """Bind semantic, order and quality evidence before applying the frozen margins."""
    if control_config!=candidate_config:
        raise ValueError('Matched training configurations differ')
    for report,config,order in ((control,control_config,control_order),
                                (candidate,candidate_config,candidate_order)):
        if report['training_config_sha256']!=config_hash(config):
            raise ValueError('Semantic report/config binding differs')
        if report['checkpoint_sha256']!=order['checkpoint_sha256']:
            raise ValueError('Order report belongs to different weights')
        if report['training_steps']!=18000 or report['training_examples_seen']!=288000:
            raise ValueError('Use the predeclared final 18k checkpoints')
    if control['edit_reference']!=candidate['edit_reference']:
        raise ValueError('Edit references differ')
    if (quality['control_checkpoint_sha256']!=control['checkpoint_sha256']
            or quality['candidate_checkpoint_sha256']!=candidate['checkpoint_sha256']):
        raise ValueError('Quality reports belong to different weights')
    semantic=compare(control,candidate)
    order=compare_robustness(control_order,candidate_order)
    checks={'order_robustness_improved':order['passed'],
            'semantic_edits_preserved':semantic['checks']['other_semantic_metric_preserved'],
            'unedited_attributes_preserved':semantic['checks']['unedited_attributes_preserved'],
            'original_prompt_accuracy_preserved':semantic['checks']['original_prompt_accuracy_preserved'],
            'seed_diversity_retained':semantic['checks']['seed_diversity_retained'],
            'model_size_unchanged':control['model_parameters']==candidate['model_parameters'],
            'quality_preserved':quality['paired_95_interval'][1]<=.01}
    return {'checks':checks,'passed':all(checks.values()),'order_comparison':order,
            'semantic_comparison':semantic,'quality_comparison':quality,
            'control_checkpoint_sha256':control['checkpoint_sha256'],
            'candidate_checkpoint_sha256':candidate['checkpoint_sha256'],
            'source_sha256':digest(Path(__file__)),
            'promotion':'A passing pilot still requires the existing comparison against the current demo',
            'limitation':'One training seed, repeated validation panels, photometrically sensitive shape probe'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('control','candidate','control-config','candidate-config','control-order',
                 'candidate-order','quality-comparison','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    read=lambda path:json.loads(path.read_text())
    result=decide(read(args.control),read(args.candidate),read(args.control_config)['config'],
                  read(args.candidate_config)['config'],read(args.control_order),read(args.candidate_order),
                  read(args.quality_comparison))
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'checks':result['checks'],'passed':result['passed'],
                      'order':result['order_comparison']},indent=2))


if __name__=='__main__':
    main()
