"""Matched, prospectively declared partial-caption repair from a frozen six-attribute parent."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from avatar_diffusion.attribute_conditioning import FIELDS, LABELS, SemanticProbe
from avatar_diffusion.reproducibility import configure, environment
from avatar_diffusion.train import build_parser, train
from experiments.local_attribute_conditioning import (
    ROOT, digest, write_json, verify_sources, evaluate_semantics, compare_results, short_panel)

RUN = ROOT / 'data/runs/partial-semantic-conditioning'
PROTOCOL = ROOT / 'experiments/results/partial-semantic-conditioning-protocol.json'


def status(stage, **details):
    write_json(RUN / 'status.json', {'stage':stage, 'pid':os.getpid(), **details})


def train_arm(role, protocol, run, weights, caption_policy, alpha_floor=0., balance_sampling=False):
    budget = protocol['generator_training']
    args = build_parser().parse_args([
        '--conditional', '--vocab', protocol['vocabulary'], '--manifest', protocol['manifest'],
        '--data-root', protocol['data_root'], '--training-selection', protocol['selection'],
        '--validation-images', '128', '--steps', str(budget['steps']), '--batch-size', '16',
        '--timesteps', '100', '--base-channels', '32', '--learning-rate', str(budget['learning_rate']), '--seed', '42',
        '--device', 'cpu', '--threads', '4', '--cache-images', '--log-every', '313',
        '--checkpoint-every', '313', '--eval-every', '3130', '--samples', '4',
        '--attribute-teacher', str(run / 'teacher/probe.pt'),
        '--attribute-weights', json.dumps(weights),
        '--training-captions', caption_policy,
        '--initialize-from', protocol['parent_checkpoint'], '--initialize-sha256', protocol['parent_sha256'],
        '--output', str(run / role)])
    args.attribute_alpha_floor = alpha_floor
    args.balance_conditioning_sampling = balance_sampling
    path = args.output / 'checkpoint.pt'
    if path.exists():
        saved = torch.load(path, weights_only=True)
        if saved['step'] == budget['steps']:
            from avatar_diffusion.training_captions import CAPTION_POLICIES
            expected_policy = CAPTION_POLICIES[caption_policy] if caption_policy != 'complete' else None
            expected_sampler = {'epoch':budget['epochs'],'next_batch':0}
            if balance_sampling:
                expected_sampler['weights_sha256'] = budget['sampling_metadata']['weights_sha256']
            if (saved['examples_seen'] != budget['examples_seen'] or saved['sampler'] != expected_sampler
                    or saved['config'].get('training_captions',{}).get('policy') != expected_policy
                    or saved['config']['attribute_conditioning']['weights'] != weights
                    or saved['config']['attribute_conditioning']['alpha_floor'] != alpha_floor
                    or saved['config'].get('conditioning_sampling') != (budget['sampling_metadata'] if balance_sampling else None)
                    or saved['config']['environment'] != environment()
                    or saved['config']['initialization']['parent_sha256'] != protocol['parent_sha256']
                    or saved['config']['initialization']['source_sha256'] != digest(ROOT/'avatar_diffusion/initialization.py')
                    or saved['config']['attribute_conditioning']['source_sha256'] != digest(ROOT/'avatar_diffusion/attribute_conditioning.py')
                    or saved['config']['train_source_sha256'] != protocol['train_fingerprint']
                    or saved['config']['attribute_conditioning']['teacher_sha256'] != digest(run / 'teacher/probe.pt')):
                raise ValueError('Completed repair arm has wrong provenance or budget')
            if caption_policy != 'complete' and saved['config']['training_captions']['source_sha256'] != digest(ROOT/'avatar_diffusion/training_captions.py'):
                raise ValueError('Completed partial-caption source changed')
            for name, sha in saved['config']['source_sha256'].items():
                if digest(ROOT / 'avatar_diffusion' / name) != sha:
                    raise ValueError('Completed repair source changed')
            return
        args.resume = path
    train(args)


@torch.no_grad()
def judge_short(run):
    """Exploratory automatic scores; the exact short requests also require visual review."""
    columns = json.loads((run / 'short-column-key.json').read_text())
    requests = json.loads((run / 'short-requests.json').read_text())
    pixels = torch.load(run / 'short-samples.pt', weights_only=True)
    saved = torch.load(run / 'judge/probe.pt', weights_only=True)
    if saved['role'] != 'semantic_evaluation_judge':
        raise ValueError('An independent judge is required')
    judge = SemanticProbe().eval()
    judge.load_state_dict(saved['model'])
    rows = {}
    absent = LABELS['facial_hair'].index('no facial hair')
    for role, images in zip(columns,pixels):
        logits = judge(images)
        predictions = {field: values.argmax(1).tolist() for field,values in logits.items()}
        # Presence sums probabilities of all positive styles, rather than choosing one style.
        beard_present = logits['facial_hair'].softmax(1)[:,absent] < .5
        cases = []
        for i,request in enumerate(requests):
            hair = LABELS['hair'][predictions['hair'][i]]
            wanted = request['requested']
            long = hair.startswith('long ')
            short = hair.startswith('short ') or hair == 'a close buzz cut'
            curly = 'curly' in hair or hair == 'long tight curls'
            straight = 'straight' in hair
            scores = {'facial_hair':bool(beard_present[i]) == (wanted['facial_hair']=='present'),
                'hair_length':long if wanted['hair_length']=='long' else short,
                'hair_texture':curly if wanted['hair_texture']=='curly' else straight}
            cases.append({**request, 'correct':scores, 'predicted_hair':hair,
                          'predicted_face_shape':LABELS['face_shape'][predictions['face_shape'][i]]})
        rows[role] = cases
    summary = {role:{field:float(np.mean([case['correct'][field] for case in cases]))
                    for field in requests[0]['requested']} for role,cases in rows.items()}
    delta = {field:summary['candidate'][field]-summary['control'][field] for field in summary['control']}
    result = {'scores':summary,'delta':delta,'cases':rows,
        'gates':{'mean_gain_10pp':float(np.mean(list(delta.values()))) >= .1,
                 'each_attribute_within_5pp':all(value >= -.05 for value in delta.values())},
        'limitation':'Automatic shared-family classifier scores cannot certify visual texture, preservation or the exact user request.',
        'judge_sha256':digest(run/'judge/probe.pt'), 'pixels_sha256':digest(run/'short-samples.pt')}
    write_json(run/'short-automatic.json',result)
    return result


def main():
    protocol = json.loads(PROTOCOL.read_text())
    try:
        verify_sources(protocol)
        configure(42,4)
        for role in ('control','candidate'):
            status(role+'_training', phase_epochs=20, prior_parent_epochs=100)
            verify_sources(protocol)
            train_arm(role,protocol,RUN,{field:.01 for field in FIELDS},'partial' if role=='candidate' else 'complete')
        for role in ('control','candidate'):
            status(role+'_evaluation')
            verify_sources(protocol)
            if not (RUN/f'semantics-{role}/metrics.json').exists():
                evaluate_semantics(role,protocol,list(FIELDS),run=RUN)
            if not (RUN/f'quality-{role}/metrics.json').exists():
                subprocess.run([sys.executable,'-m','avatar_diffusion.evaluate_quality',
                    '--checkpoint',str(RUN/role/'checkpoint.pt'),'--manifest',protocol['manifest'],
                    '--data-root',protocol['data_root'],'--inception-weights',protocol['inception_weights'],
                    '--count','512','--output',str(RUN/f'quality-{role}')],check=True)
        if not (RUN/'short-samples.pt').exists():
            short_panel(run=RUN)
        result = compare_results(list(FIELDS),run=RUN,caption_policies=('complete','partial'))
        # This repair tests short text; the original six-loss acquisition trial stays failed.
        metrics = result['attribute_edit_success']
        result['gates'] = {
            'complete_color_noninferiority_5pp':metrics['face_color']['paired95'][0] >= -.05,
            'complete_other_mean_point_nonregression_5pp':float(np.mean([metrics[f]['delta'] for f in FIELDS if f!='face_color'])) >= -.05,
            'quality_degradation_within_0.02':result['quality']['paired_95_interval'][1] <= .02,
            'preservation_within_10pp':result['auxiliary']['preservation']['paired95'][0] >= -.1,
            'seed_diversity_retained':result['auxiliary']['seed_diversity']['candidate'] >= .8*result['auxiliary']['seed_diversity']['control'],
            **judge_short(RUN)['gates']}
        result['numeric_pass'] = all(result['gates'].values())
        result['decision'] = 'pending mandatory blind visual short review'
        result['comparison'] = 'Same six-attribute parent;20 additional epochs each. Caption policy is the intervention; same losses/weights/learning rate in both arms.'
        write_json(RUN/'comparison.json',result)
        subprocess.run([sys.executable,'-m','experiments.render_attribute_comparison','--run',str(RUN),
            '--protocol',str(PROTOCOL),'--output',str(RUN/'visual-review')],check=True)
        status('evaluation_complete_visual_pending', numeric_pass=result['numeric_pass'], demo_changed=False)
    except Exception as error:
        status('error',error=repr(error))
        raise


if __name__ == '__main__': main()
