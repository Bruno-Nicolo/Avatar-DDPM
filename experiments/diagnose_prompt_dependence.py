"""Train-only fixed-noise test of generic beard-prompt dependence, without fitting weights."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import torch

from avatar_diffusion.attribute_conditioning import FIELDS, LABELS, load_teacher
from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.reproducibility import configure
from avatar_diffusion.sample_conditional import load_model
from avatar_diffusion.training_captions import training_example


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--teacher',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=Path('data/prepared/manifest.json'))
    parser.add_argument('--data-root',type=Path,default=Path('data/raw/cartoonset10k'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args();configure(42,4)
    model,vocab,saved=load_model(args.checkpoint)
    teacher,_=load_teacher(args.teacher,torch.device('cpu'),{f:.01 for f in FIELDS})
    manifest=json.loads(args.manifest.read_text())
    names=sorted(row['image'] for row in manifest['records'] if row['split']=='train')
    random.Random(42).shuffle(names)
    selected={False:[],True:[]};metadata={};counts={False:0,True:0}
    for name in names:
        a=read_attributes((args.data_root/name).with_suffix('.csv'))
        positive=ATTRIBUTE_LABELS['facial_hair'][a['facial_hair']]!='no facial hair'
        counts[positive]+=1
        if len(selected[positive])<16:
            selected[positive].append(name);metadata[name]=a
    names=selected[False]+selected[True]
    if len(names)!=32:raise ValueError('Require16 train images per beard-presence category')
    originals=[];edits=[];truth=[]
    for name in names:
        attrs=metadata[name];positive=ATTRIBUTE_LABELS['facial_hair'][attrs['facial_hair']]!='no facial hair'
        changed=dict(attrs,facial_hair=ATTRIBUTE_LABELS['facial_hair'].index('no facial hair' if positive else 'a full beard'))
        originals.append(training_example(attrs,['face_shape','facial_hair','hair'],True,True)[0])
        edits.append(training_example(changed,['face_shape','facial_hair','hair'],True,True)[0])
        truth.append(positive)
    def context(prompts):
        pairs=[vocab.encode(p) for p in prompts]
        ids=torch.stack([torch.from_numpy(p[0]) for p in pairs]);mask=torch.stack([torch.from_numpy(p[1]) for p in pairs])
        if (ids==vocab.token_to_id['<unk>']).any():raise ValueError('Unknown diagnostic vocabulary')
        return model.denoiser.encode_text(ids,mask)
    factual=context(originals);edited=context(edits)
    clean=torch.stack([torch.from_numpy(load_normalized_image(args.data_root/name)) for name in names])
    truth=torch.tensor(truth);absent=LABELS['facial_hair'].index('no facial hair')
    def probability(image):return 1-teacher(image)['facial_hair'].softmax(1)[:,absent]
    real=probability(clean)
    noise=torch.randn(clean.shape,generator=torch.Generator().manual_seed(42))
    rows=[]
    for timestep in (20,40,60):
        t=torch.full((32,),timestep,dtype=torch.long);noisy=model.noisy_image(clean,t,noise)
        alpha=model.cumulative_alphas[timestep]
        recon=[]
        for ctx in (factual,edited):
            eps=model.predict(noisy,t,ctx)
            recon.append(((noisy-(1-alpha).sqrt()*eps)/alpha.sqrt()).clamp(-1,1))
        probabilities=[probability(x) for x in recon]
        directed=(probabilities[1]-probabilities[0])*torch.where(truth,-1.,1.)
        ce=[]
        for p in probabilities:
            ce.append(float(-torch.where(truth,p,1-p).clamp_min(1e-7).log().mean()))
        rows.append({'timestep':timestep,'alpha_bar':float(alpha),'directed_probability_change':float(directed.mean()),
            'factual_target_ce_with_factual_text':ce[0],'factual_target_ce_with_opposite_text':ce[1],
            'reconstruction_rmse_between_prompts':float((recon[1]-recon[0]).square().mean().sqrt()),
            'per_image_directed_change':directed.tolist()})
    real_accuracy=float(((real>=.5)==truth).float().mean())
    passed=real_accuracy>=.9 and all(row['directed_probability_change']>=.1 for row in rows[:2])
    report={'train_only':True,'no_fitting':True,'training_presence_counts':{str(k):v for k,v in counts.items()},
        'real_balanced32_presence_accuracy':real_accuracy,'rows':rows,'check_passed':passed,
        'diagnostic_gate':'Real32 coarse accuracy>=90%; changing only text changes requested beard probability by>=10pp at t20 and40. Diagnostic, not validation acceptance.',
        'names':names,'prompts':originals,'edited_prompts':edits,'checkpoint_sha256':digest(args.checkpoint),
        'teacher_sha256':digest(args.teacher),'source_sha256':digest(Path(__file__)),
        'limitation':'Fixed-noise train-image diagnostic; success alone cannot certify visual edits or held-out generation.'}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k in ('real_balanced32_presence_accuracy','rows','check_passed','training_presence_counts')},indent=2))
    if args.check and not passed:raise SystemExit(1)


if __name__=='__main__':main()
