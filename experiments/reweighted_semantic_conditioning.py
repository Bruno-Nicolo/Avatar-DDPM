"""Matched fixed10-epoch hair/color CE-weight pilot; architecture and caption policy fixed."""
import argparse
import json
import os
import subprocess
import sys

from avatar_diffusion.attribute_conditioning import FIELDS
from avatar_diffusion.reproducibility import configure
from experiments.check_short_conditioning import check
from experiments.partial_semantic_conditioning import train_arm,judge_short
from experiments.local_attribute_conditioning import ROOT,write_json,verify_sources,evaluate_semantics,compare_results,short_panel

RUN=ROOT/'data/runs/reweighted-semantic-conditioning'
PROTOCOL=ROOT/'experiments/results/reweighted-semantic-conditioning-protocol.json'


def status(stage,**details):write_json(RUN/'status.json',{'stage':stage,'pid':os.getpid(),**details})


def evaluate_arm(role,protocol):
    verify_sources(protocol);configure(42,4)
    if not (RUN/f'semantics-{role}/metrics.json').exists():
        evaluate_semantics(role,protocol,list(FIELDS),run=RUN)
    if not (RUN/f'quality-{role}/metrics.json').exists():
        subprocess.run([sys.executable,'-m','avatar_diffusion.evaluate_quality','--checkpoint',str(RUN/role/'checkpoint.pt'),
            '--manifest',protocol['manifest'],'--data-root',protocol['data_root'],
            '--inception-weights',protocol['inception_weights'],'--count','512','--output',str(RUN/f'quality-{role}')],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate-arm',choices=('control','candidate'))
    args=parser.parse_args();protocol=json.loads(PROTOCOL.read_text())
    if args.evaluate_arm:
        evaluate_arm(args.evaluate_arm,protocol)
        return
    control_evaluation=None
    try:
        verify_sources(protocol);configure(42,4)
        for role in ('control','candidate'):
            status(role+'_training',phase_epochs=10,prior_parent_epochs=120)
            verify_sources(protocol)
            train_arm(role,protocol,RUN,protocol['generator_training']['weights'][role],'partial')
            if role=='control':
                with (RUN/'control-evaluation.log').open('w') as log:
                    control_evaluation=subprocess.Popen([sys.executable,'-u','-m','experiments.reweighted_semantic_conditioning','--evaluate-arm','control'],stdout=log,stderr=subprocess.STDOUT)
        status('waiting_control_evaluation')
        if control_evaluation.wait()!=0:raise RuntimeError('Control evaluation failed; inspect control-evaluation.log')
        status('candidate_evaluation')
        evaluate_arm('candidate',protocol)
        if not (RUN/'short-samples.pt').exists():short_panel(run=RUN)
        result=compare_results(list(FIELDS),run=RUN)
        short=judge_short(RUN)
        exact=check(RUN/'candidate/checkpoint.pt',RUN/'teacher/probe.pt',RUN/'judge/probe.pt',RUN/'exact-user-check.json')
        metrics=result['attribute_edit_success']
        other=[field for field in FIELDS if field not in ('face_color','hair')]
        result['gates']={
            'complete_color_noninferiority_5pp':metrics['face_color']['paired95'][0]>=-.05,
            'complete_hair_noninferiority_5pp':metrics['hair']['paired95'][0]>=-.05,
            'other_mean_point_nonregression_5pp':sum(metrics[f]['delta'] for f in other)/len(other)>=-.05,
            'quality_degradation_within_0.02':result['quality']['paired_95_interval'][1]<=.02,
            'preservation_within_10pp':result['auxiliary']['preservation']['paired95'][0]>=-.1,
            'seed_diversity_retained':result['auxiliary']['seed_diversity']['candidate']>=.8*result['auxiliary']['seed_diversity']['control'],
            'short_texture_gain_10pp':short['delta']['hair_texture']>=.1,
            'short_beard_and_length_within_5pp':all(short['delta'][f]>=-.05 for f in ('facial_hair','hair_length')),
            'exact_user_both_classifier_check':exact['classifier_check_passed']}
        result['numeric_pass']=all(result['gates'].values())
        result['comparison']='Both use partial captions from the same120-epoch parent;10 additional epochs each. Only weights differ: hair0.01->0.03, face_color0.01->0.02.'
        result['decision']='pending mandatory fresh blind visual review'
        write_json(RUN/'comparison.json',result)
        subprocess.run([sys.executable,'-m','experiments.render_attribute_comparison','--run',str(RUN),'--protocol',str(PROTOCOL),'--output',str(RUN/'visual-review')],check=True)
        subprocess.run([sys.executable,str(RUN/'analysis-scripts/blind_short_review.py')],check=True)
        status('evaluation_complete_visual_pending',numeric_pass=result['numeric_pass'],demo_changed=False)
    except BaseException as error:
        if control_evaluation is not None and control_evaluation.poll() is None:
            control_evaluation.terminate();control_evaluation.wait()
        status('error',error=repr(error));raise


if __name__=='__main__':main()
