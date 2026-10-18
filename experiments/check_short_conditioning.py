"""Replay the exact user seed42 request and check both qualified frozen classifiers."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from avatar_diffusion.attribute_conditioning import ARCHITECTURE,LABELS,SemanticProbe
from avatar_diffusion.reproducibility import configure
from avatar_diffusion.sample_conditional import load_model,sample_prompt,save_image

PROMPT='a cartoon avatar with a round face, with facial hair, long curly hair.'


@torch.no_grad()
def check(checkpoint,teacher,judge,output):
    configure(42,4)
    model,vocab,_=load_model(checkpoint)
    image=sample_prompt(model,vocab,PROMPT,42)
    scores={}
    for role,path,expected in [('teacher',teacher,'semantic_training_teacher'),('judge',judge,'semantic_evaluation_judge')]:
        saved=torch.load(path,weights_only=True)
        if (saved['role']!=expected or saved['architecture']!=ARCHITECTURE or saved['labels']!=LABELS
                or not saved['eligible']['hair'] or not saved['eligible']['facial_hair']):
            raise ValueError('Exact request check requires both qualified roles with unchanged labels')
        classifier=SemanticProbe().eval().requires_grad_(False);classifier.load_state_dict(saved['model'])
        logits=classifier(image[None]);prob=logits['facial_hair'].softmax(1)
        presence=float(1-prob[0,LABELS['facial_hair'].index('no facial hair')])
        hair=LABELS['hair'][logits['hair'].argmax(1).item()]
        shape=LABELS['face_shape'][logits['face_shape'].argmax(1).item()]
        scores[role]={'hair':hair,'facial_hair_presence_probability':presence,'face_shape':shape,
                      'passed':hair=='long tight curls' and presence>=.9,
                      'classifier_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    report={'prompt':PROMPT,'seed':42,'scores':scores,'classifier_check_passed':all(s['passed'] for s in scores.values()),
        'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'limitation':'Both classifier checks plus mandatory visual review; this test alone cannot certify visible curls or beard.'}
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');save_image(image,output.with_suffix('.png'))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','teacher','judge','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--check',action='store_true');args=p.parse_args()
    report=check(args.checkpoint,args.teacher,args.judge,args.output)
    print(json.dumps(report,indent=2))
    if args.check and not report['classifier_check_passed']:raise SystemExit(1)


if __name__=='__main__':main()
