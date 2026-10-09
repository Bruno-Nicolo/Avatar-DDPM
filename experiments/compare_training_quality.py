"""Apply prospective quality-first gates to continuation and demo comparisons."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from experiments import compare_selection
from experiments.compare_ablation import compare


def decide(control, candidate, control_config, candidate_config, quality, mode):
    """Require paired evidence, allowing only the explicitly named intervention."""
    if mode not in ('duration', 'demo'):
        raise ValueError('Mode must be duration or demo')
    for report, config in ((control, control_config), (candidate, candidate_config)):
        if report['training_config_sha256'] != compare_selection.config_hash(config):
            raise ValueError('Report and config hashes differ')
    for label, report in (('control', control), ('candidate', candidate)):
        if quality[label + '_checkpoint_sha256'] != report['checkpoint_sha256']:
            raise ValueError('Quality and semantic checkpoint hashes differ')
    reference = candidate['edit_reference']
    if reference['wrapper_sha256'] != compare_selection.digest(Path(compare_selection.__file__)):
        raise ValueError('Edit-reference wrapper source differs')
    paired = deepcopy(candidate)
    if mode == 'duration':
        if control_config != candidate_config or control['edit_reference'] != reference:
            raise ValueError('Duration requires identical config and edit reference')
    else:
        compare_selection.validate_configs(control_config, candidate_config)
        if reference['checkpoint_sha256'] != control['checkpoint_sha256']:
            raise ValueError('Demo comparison requires demo edit reference')
        paired['training_config_sha256'] = control['training_config_sha256']
    semantic = compare(control, paired, training_duration=True)
    metrics = semantic['metrics']
    checks = {
        'semantic_edits_preserved': all(metrics[field]['paired_95_interval'][0] >= -.05
                                       for field in ('color_edit_success', 'shape_edit_success')),
        'unedited_attributes_preserved': semantic['checks']['unedited_attributes_preserved'],
        'original_prompt_accuracy_preserved': semantic['checks']['original_prompt_accuracy_preserved'],
        'seed_diversity_retained': semantic['checks']['seed_diversity_retained'],
        'model_size_unchanged': control['model_parameters'] == candidate['model_parameters'],
    }
    upper = quality['paired_95_interval'][1]
    if mode == 'duration':
        checks['quality_improved'] = upper < 0
    else:
        checks['quality_preserved'] = upper <= .01
        checks['color_semantic_improvement'] = semantic['checks']['color_semantic_improvement']
    return {'mode': mode, 'checks': checks, 'passed': all(checks.values()),
            'semantic_comparison': semantic, 'quality_comparison': quality,
            'training_config_sha256': {'control': control['training_config_sha256'],
                                       'candidate': candidate['training_config_sha256']},
            'allowed_changes': ['training duration'] if mode == 'duration' else
                               ['training duration', 'training count and selection'],
            'limitation': 'Paired validation-panel evidence from one training seed; demo comparison does not isolate duration'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('control', 'candidate', 'control-config', 'candidate-config', 'quality-comparison', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--mode', choices=('duration', 'demo'), required=True)
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text())
    result = decide(read(args.control), read(args.candidate), read(args.control_config)['config'],
                    read(args.candidate_config)['config'], read(args.quality_comparison), args.mode)
    result['comparator_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'mode': result['mode'], 'checks': result['checks'], 'passed': result['passed']}, indent=2))


if __name__ == '__main__':
    main()
