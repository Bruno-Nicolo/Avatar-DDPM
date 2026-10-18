"""Matched conditioning-cell image sampling pilot; primary short checks precede costly full evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from avatar_diffusion.attribute_conditioning import FIELDS
from avatar_diffusion.reproducibility import configure, environment
from experiments.local_attribute_conditioning import ROOT, digest, write_json, verify_sources, short_panel
from experiments.partial_semantic_conditioning import train_arm, judge_short
from experiments.check_short_conditioning import check

RUN = ROOT / 'data/runs/resampled-semantic-conditioning'
PROTOCOL = ROOT / 'experiments/results/resampled-semantic-conditioning-protocol.json'


def status(stage, **details):
    write_json(RUN/'status.json', {'stage':stage, 'pid':os.getpid(), **details})


def main():
    protocol=json.loads(PROTOCOL.read_text())
    try:
        verify_sources(protocol);configure(42,4)
        runtime={'environment':environment(),'protocol_sha256':digest(PROTOCOL),'device':'cpu'}
        path=RUN/'runtime.json'
        if path.exists() and json.loads(path.read_text())!=runtime:
            raise ValueError('Changed runtime/protocol; strict continuation refused')
        write_json(path,runtime)
        for role in ('control','candidate'):
            status(role+'_training',phase_cycles=16,prior_parent_epochs=166)
            verify_sources(protocol)
            train_arm(role,protocol,RUN,protocol['generator_training']['image_weights'],
                      'covered',alpha_floor=.001,
                      balance_sampling=protocol['generator_training']['balance_sampling'][role])
        configure(42,4);verify_sources(protocol)
        left,right=[torch.load(RUN/r/'checkpoint.pt',weights_only=True) for r in ('control','candidate')]
        a,b=[dict(s['config']) for s in (left,right)]
        assert a.pop('conditioning_sampling',None) is None
        assert b.pop('conditioning_sampling')==protocol['generator_training']['sampling_metadata']
        assert a['loader'].pop('shuffle')=='seed_plus_epoch'
        assert b['loader'].pop('shuffle')=='conditioning_cells_with_replacement_seed_plus_cycle'
        if a!=b:raise ValueError('Arms differ beyond declared image sampling policy')
        status('primary_short_evaluation')
        exact={role:check(RUN/role/'checkpoint.pt',RUN/'teacher/probe.pt',RUN/'judge/probe.pt',RUN/f'exact-{role}.json') for role in ('control','candidate')}
        if not (RUN/'short-samples.pt').exists():short_panel(run=RUN)
        short=judge_short(RUN)
        gates={'short_texture_gain_10pp':short['delta']['hair_texture']>=.1,
               'short_beard_length_within_5pp':all(short['delta'][f]>=-.05 for f in ('facial_hair','hair_length')),
               'exact_candidate_both_classifiers':exact['candidate']['classifier_check_passed']}
        write_json(RUN/'primary-decision.json',{'gates':gates,'primary_pass':all(gates.values()),
                  'demo_changed':False,'full_validation':'not yet run; prospectively conditional on primary automatic and visual checks',
                  'limitation':'Automatic checks cannot certify visible curls; fresh blind review mandatory.'})
        subprocess.run([sys.executable,str(RUN/'analysis-scripts/blind_short_review.py')],check=True)
        status('primary_complete_visual_pending',primary_pass=all(gates.values()),demo_changed=False)
    except BaseException as error:
        status('error',error=repr(error));raise


if __name__=='__main__':main()
