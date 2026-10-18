"""Freeze and run a matched local pilot of generic short-caption supervision."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parent.parent
RUN=ROOT/'data/runs/generic-caption-conditioning'
PROTOCOL=ROOT/'experiments/results/generic-caption-conditioning-protocol.json'
RUNTIME=RUN/'runtime'
SEED=20261018
CYCLES=12


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)
def execute(command,log=None):
    env=dict(os.environ,PYTHONPATH=str(RUNTIME))
    if log is None:subprocess.run(command,cwd=RUNTIME,env=env,check=True)
    else:
        with log.open('w') as stream:subprocess.run(command,cwd=RUNTIME,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
def worker(command):execute([sys.executable,str(Path(__file__).resolve()),command])
def verify(p):
    for name,h in p['sha256'].items():
        if digest(ROOT/name)!=h:raise ValueError('Frozen experiment input changed: '+name)


def confirmation_requests():
    from avatar_diffusion.attribute_conditioning import FIELDS,LABELS
    forbidden={(0,4),(4,6)}
    counters=dict.fromkeys(FIELDS,0);rows=[];rng=random.Random(20261020)
    for group in range(6):
        omitted={FIELDS[group],FIELDS[(group+1)%6]}
        for local in range(4):
            clauses=[];targets={}
            for field in FIELDS:
                if field in omitted:continue
                index=counters[field];counters[field]+=1
                if field=='hair':target='long' if index%2==0 else 'short';phrase=target+' hair'
                elif field in ('facial_hair','glasses'):
                    present=(index//2+ (group if field=='glasses' else 0))%2==0
                    target='present' if present else 'absent'
                    phrase=('with facial hair' if field=='facial_hair' else 'with glasses') if present else ('no facial hair' if field=='facial_hair' else 'no glasses')
                else:
                    offset={'face_color':5,'face_shape':2,'hair_color':3}[field]
                    target=LABELS[field][(index+offset)%len(LABELS[field])];phrase=target
                targets[field]=target;clauses.append([field,phrase])
            if 'face_color' in targets and 'face_shape' in targets:
                color=LABELS['face_color'].index(targets['face_color']);shape=LABELS['face_shape'].index(targets['face_shape'])
                while (color,shape) in forbidden:color=(color+1)%len(LABELS['face_color'])
                targets['face_color']=LABELS['face_color'][color]
                for clause in clauses:
                    if clause[0]=='face_color':clause[1]=targets['face_color']
            rng.shuffle(clauses);parts=[c[1] for c in clauses]
            if parts[0].startswith('with '):parts[0]=parts[0][5:]
            rows.append(dict(index=len(rows),group=group,prompt='a cartoon avatar with '+', '.join(parts)+'.',targets=targets))
    assert len(rows)==24 and all(v==16 for v in counters.values())
    return rows


def prepare():
    if PROTOCOL.exists() or RUNTIME.exists():raise ValueError('Use existing frozen runtime; do not replace an experiment')
    RUNTIME.mkdir(parents=True)
    for folder in ('avatar_diffusion','experiments','tests'):
        (RUNTIME/folder).mkdir()
        for source in (ROOT/folder).glob('*.py'):shutil.copy2(source,RUNTIME/folder/source.name)
    with zipfile.ZipFile(ROOT/'checkpoints/conditional-semantic-5000-32x32/training-sources.zip') as archive:
        archive.extractall(RUNTIME)
    # Only objective/caption/trainer sources change; forward/data sources stay exactly as declared by the parent.
    for name in ('train.py','attribute_conditioning.py','training_captions.py'):
        shutil.copy2(ROOT/'avatar_diffusion'/name,RUNTIME/'avatar_diffusion'/name)
    for folder in ('data','checkpoints'):(RUNTIME/folder).symlink_to(ROOT/folder,target_is_directory=True)
    execute([sys.executable,'-m','unittest','discover','-s','tests'],RUN/'tests.log')
    worker('qualify')


def qualify():
    import torch
    from avatar_diffusion.attribute_conditioning import FIELDS,COARSE_LABELS,semantic_targets
    from avatar_diffusion.captions import Vocabulary,caption_from_attributes
    from avatar_diffusion.dataset import AvatarDataset
    from avatar_diffusion.data import read_attributes
    from avatar_diffusion.training_captions import augment_batch
    from avatar_diffusion.training_sampling import conditioning_sampling_weights,CellBalancedBatchSampler
    from avatar_diffusion.reproducibility import configure,environment
    configure(SEED,4)
    manifest=ROOT/'data/prepared/manifest.json';data_root=ROOT/'data/raw/cartoonset10k'
    all_train=AvatarDataset(manifest,data_root,'train')
    vocab=Vocabulary.from_training_captions(caption_from_attributes(read_attributes((data_root/name).with_suffix('.csv'))) for name in all_train.names)
    write(RUN/'vocab.json',dict(tokens=vocab.tokens,max_length=vocab.max_length))
    parent_path=ROOT/'checkpoints/conditional-semantic-5000-32x32/checkpoint.pt'
    saved=torch.load(parent_path,weights_only=True);config=saved['config']
    assert list(vocab.tokens)==config['text']['tokens'] and vocab.max_length==config['text']['max_length']
    for name in ('ddpm.py','conditional_unet.py','text_encoder.py','data.py','dataset.py','captions.py','attribute_labels.py'):
        assert digest(RUNTIME/'avatar_diffusion'/name)==config['source_sha256'][name],name
    selection=json.loads((ROOT/'experiments/results/stratified-5000-selection.json').read_text())['images']
    data=AvatarDataset(manifest,data_root,'train',vocabulary=vocab,selection=selection)
    validation=AvatarDataset(manifest,data_root,'validation',128,vocab)
    assert data.fingerprint()==config['train_source_sha256'] and validation.fingerprint()==config['validation_source_sha256']
    full=AvatarDataset(manifest,data_root,'train',vocabulary=vocab)
    assert full.fingerprint()==config['attribute_conditioning']['teacher_train_source_sha256']
    ids=torch.stack([row[0] for row in data.encoded]);masks=torch.stack([row[1] for row in data.encoded])
    attrs=[read_attributes((data_root/n).with_suffix('.csv')) for n in data.names]
    lookup={tuple(row.tolist()):a for row,a in zip(ids,attrs)}
    target_values=torch.tensor([semantic_targets(a) for a in attrs])
    weights,sampling=conditioning_sampling_weights(target_values)
    audits={}
    for role,policy in [('control','covered'),('candidate','practical')]:
        sampler=CellBalancedBatchSampler(len(data),16,SEED,weights);iterator=iter(sampler)
        counts={f:Counter() for f in COARSE_LABELS};sizes=Counter();complete=0
        for step in range(CYCLES*313):
            try:indices=next(iterator)
            except StopIteration:iterator=iter(sampler);indices=next(iterator)
            before=ids[indices];batch=(None,before,masks[indices])
            after,fine,coarse=augment_batch(batch,vocab,lookup,SEED,step,policy=policy,batches_per_epoch=313)
            is_complete=(after[1]==before).all(1)
            complete+=int(is_complete.sum())
            for row in range(len(indices)):
                if not is_complete[row]:
                    size=int((fine[row]>=0).sum())+sum(int(v[row]>=0) for v in coarse.values());sizes[size]+=1
                for field,values in coarse.items():
                    if values[row]>=0:counts[field][COARSE_LABELS[field][int(values[row])]]+=1
            sampler.advance()
        audits[role]=dict(policy=policy,presentations=CYCLES*5000,complete=complete,partial_cardinalities=dict(sizes),coarse_target_counts={f:dict(c) for f,c in counts.items()})
    assert 4 not in audits['candidate']['partial_cardinalities']
    assert set(audits['candidate']['partial_cardinalities'])=={1,2,3,5,6}
    for field,categories in [('hair',('long','short')),('glasses',('present','absent')),('facial_hair',('present','absent'))]:
        assert all(audits['candidate']['coarse_target_counts'][field].get(c,0)>=100 for c in categories),(field,audits)
    write(RUN/'training-qualification.json',dict(audits=audits,training_only=True,vocabulary_images=len(full),vocabulary_size=len(vocab.tokens),capacity=vocab.max_length,sampling=sampling))
    requests=confirmation_requests()
    for request in requests:assert not (vocab.encode(request['prompt'])[0]==1).any()
    visual=[0,1,2,3]*6;random.Random(20261021).shuffle(visual)
    paths=[]
    for folder in ('avatar_diffusion','experiments','tests'):paths += list((RUNTIME/folder).glob('*.py'))
    paths += [Path(__file__).resolve(),parent_path,ROOT/'checkpoints/conditional-semantic-5000-32x32/training-sources.zip',
        ROOT/'checkpoints/semantic-probes-full-train/teacher.pt',ROOT/'checkpoints/semantic-probes-full-train/judge.pt',manifest,
        ROOT/'experiments/results/stratified-5000-selection.json',RUN/'vocab.json',RUN/'training-qualification.json',RUN/'tests.log',
        ROOT/'data/runs/practical-conditioning-70/quality-candidate/metrics.json',ROOT/'data/runs/practical-conditioning-70/quality-candidate/features.pt',
        ROOT/'data/runs/local-attribute-conditioning/inception.pth']
    p=dict(experiment='Matched generic-caption and coarse-supervision pilot; fixed12 cycles',parent=str(parent_path.relative_to(ROOT)),parent_sha256=digest(parent_path),
        seed=SEED,cycles=CYCLES,steps=CYCLES*313,presentations_per_arm=CYCLES*5000,lineage_presentations=910000+CYCLES*5000,
        learning_rate=.0001,batch_size=16,threads=4,device='cpu',sampling=sampling,
        losses=config['attribute_conditioning']['weights'],alpha_floor=.001,policies=dict(control='covered',candidate='practical'),
        teacher='checkpoints/semantic-probes-full-train/teacher.pt',judge='checkpoints/semantic-probes-full-train/judge.pt',
        vocabulary='data/runs/generic-caption-conditioning/vocab.json',requests=requests,seeds=[0,1,7,42],visual_seed_indices=visual,
        absolute_goal='Point accuracy>=70% for each six attributes AND long-hair requests separately; assistant visual>=70%/field, uncertainty failure. No confidence-lower-bound requirement.',
        relative_pilot='Compare candidate and matched control; report all deltas. An arm merits quality assessment if long-hair point accuracy improves>=10pp over the selected demo, other-five mean delta>=-5pp, beard/glasses each>=-5pp and joint4-attribute success does not decrease. This relative criterion is separate from the absolute70% goal.',
        quality='For any relatively promising arm, compare matched512 actual-text KID against the already evaluated selected demo; paired95 upper delta<=+0.02 tolerance. Absolute-goal failure alone does not block this relative selection assessment.',
        scope='New24 four-attribute requests,16 prompts64 seeds/head; visible hair only,8 long/8 short. Four-clause partial training withheld. All words known; masks/orders changed only in training. Old32 short requests remain diagnostic, not new confirmation.',
        limitations=['Intervention changes caption curriculum and faithful label granularity together, not an isolated text/order effect.',
            'Teacher and judge unchanged; real bald recall3/7, so absent-hair automatic success is not a primary gate. Bald training labels remain unchanged.',
            'Fresh optimizer/sampler/RNG for both arms, new shared seed avoids replaying the parent seed42 sequence.',
            'Synthetic confirmation texts manually designed; shared-family judge and assistant visual review are exploratory. Human review pending.',
            'No automatic demo replacement; user-selected checkpoint remains fixed even if another experimental arm improves.'],
        environment=environment(),sha256={str(f.relative_to(ROOT)):digest(f) for f in sorted(set(paths))})
    assert not PROTOCOL.exists();write(PROTOCOL,p);write(RUN/'status.json',dict(stage='declared',pid=os.getpid(),demo_changed=False))
    print('Qualified and frozen12 cycles; generic targets:',json.dumps(audits['candidate']['coarse_target_counts']),flush=True)


def train_arm(role,p):
    import torch
    output=RUN/role;checkpoint=output/'checkpoint.pt'
    args=[sys.executable,'-u','-m','avatar_diffusion.train','--conditional','--vocab',str(ROOT/p['vocabulary']),
        '--manifest',str(ROOT/'data/prepared/manifest.json'),'--data-root',str(ROOT/'data/raw/cartoonset10k'),
        '--training-selection',str(ROOT/'experiments/results/stratified-5000-selection.json'),'--validation-images','128',
        '--steps',str(p['steps']),'--batch-size','16','--timesteps','100','--base-channels','32','--learning-rate',str(p['learning_rate']),
        '--seed',str(p['seed']),'--threads','4','--device','cpu','--cache-images','--samples','4',
        '--log-every','313','--checkpoint-every','313','--eval-every','3130','--attribute-teacher',str(ROOT/p['teacher']),
        '--attribute-weights',json.dumps(p['losses']),'--attribute-alpha-floor','0.001','--training-captions',p['policies'][role],
        '--balance-conditioning-sampling','--initialize-from',str(ROOT/p['parent']),'--initialize-sha256',p['parent_sha256'],'--output',str(output)]
    if checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=True)
        if saved['step']==p['steps']:
            assert saved['examples_seen']==p['presentations_per_arm'] and saved['config']['initialization']['parent_sha256']==p['parent_sha256']
            assert saved['config']['seed']==p['seed'] and saved['config']['training_captions']['policy']==__import__('avatar_diffusion.training_captions',fromlist=['CAPTION_POLICIES']).CAPTION_POLICIES[p['policies'][role]]
            for name,h in saved['config']['source_sha256'].items():assert digest(RUNTIME/'avatar_diffusion'/name)==h,name
            return
        args+=['--resume',str(checkpoint)]
    execute(args)


def run():
    p=json.loads(PROTOCOL.read_text());verify(p)
    for role in ('control','candidate'):
        verify(p);write(RUN/'status.json',dict(stage='training',role=role,pid=os.getpid(),demo_changed=False))
        print('Training',role,flush=True);train_arm(role,p)
    worker('evaluate')


def evaluate():
    import torch
    import numpy as np
    from avatar_diffusion.attribute_conditioning import SemanticProbe,LABELS,FIELDS
    from avatar_diffusion.sample_conditional import load_model,sample_prompt
    from avatar_diffusion.reproducibility import configure
    from experiments.evaluate_practical_conditioning import predict
    configure(SEED,4);p=json.loads(PROTOCOL.read_text());verify(p)
    saved=torch.load(ROOT/p['judge'],weights_only=True);assert saved['role']=='semantic_evaluation_judge'
    judge=SemanticProbe().eval();judge.load_state_dict(saved['model']);results={}
    for role in ('reference','control','candidate'):
        path=ROOT/p['parent'] if role=='reference' else RUN/role/'checkpoint.pt'
        output=RUN/f'evaluation-{role}';output.mkdir(exist_ok=True)
        model,vocab,_=load_model(path);rows=[]
        with torch.no_grad():
            for request in p['requests']:
                cache=output/f"case-{request['index']:02d}.pt"
                if cache.exists():
                    record=torch.load(cache,weights_only=True);assert record['request']==request and record['protocol_sha256']==digest(PROTOCOL)
                else:
                    pixels=torch.stack([sample_prompt(model,vocab,request['prompt'],s) for s in p['seeds']]);logits=judge(pixels)
                    record=dict(request=request,pixels=pixels,predicted={f:predict(logits,f) for f in FIELDS},protocol_sha256=digest(PROTOCOL))
                    temporary=cache.with_suffix('.tmp');torch.save(record,temporary);temporary.replace(cache)
                for i,seed in enumerate(p['seeds']):
                    predicted={f:record['predicted'][f][i] for f in request['targets']}
                    rows.append(dict(case=request['index'],seed=seed,prompt=request['prompt'],targets=request['targets'],predicted=predicted,
                                     correct={f:predicted[f]==v for f,v in request['targets'].items()}))
                print('evaluation',role,request['index']+1,'/24',flush=True)
        metrics={}
        for f in FIELDS:
            selected=[r for r in rows if f in r['targets']];assert len(selected)==64
            metrics[f]=dict(accuracy=float(np.mean([r['correct'][f] for r in selected])),correct=sum(r['correct'][f] for r in selected),total=64,
                by_target={v:dict(correct=sum(r['correct'][f] for r in selected if r['targets'][f]==v),total=sum(r['targets'][f]==v for r in selected)) for v in sorted({r['targets'][f] for r in selected})})
        long=[r['correct']['hair'] for r in rows if r['targets'].get('hair')=='long'];assert len(long)==32
        results[role]=dict(metrics=metrics,long_accuracy=float(np.mean(long)),joint_accuracy=float(np.mean([all(r['correct'].values()) for r in rows])),
                           absolute_goal=bool(all(m['accuracy']>=.7 for m in metrics.values()) and np.mean(long)>=.7),
                           checkpoint_sha256=digest(path),rows=rows,protocol_sha256=digest(PROTOCOL))
        write(output/'metrics.json',results[role])
    promising={}
    for role in ('control','candidate'):
        ref=results['reference'];arm=results[role];other=[f for f in FIELDS if f!='hair']
        promising[role]=bool(arm['long_accuracy']-ref['long_accuracy']>=.1 and
          np.mean([arm['metrics'][f]['accuracy']-ref['metrics'][f]['accuracy'] for f in other])>=-.05 and
          all(arm['metrics'][f]['accuracy']-ref['metrics'][f]['accuracy']>=-.05 for f in ('facial_hair','glasses')) and arm['joint_accuracy']>=ref['joint_accuracy'])
    write(RUN/'automatic-comparison.json',dict(models={r:{k:v for k,v in m.items() if k!='rows'} for r,m in results.items()},relative_promising=promising,
        absolute_goal={r:bool(m['absolute_goal']) for r,m in results.items()},visual_review='pending',demo_changed=False))
    render_review(p)
    write(RUN/'status.json',dict(stage='automatic_complete_visual_pending',relative_promising=promising,demo_changed=False))


def render_review(p):
    import secrets,textwrap
    import torch
    from PIL import Image,ImageDraw
    output=RUN/'visual-review'
    if output.exists():return
    output.mkdir();order=['reference','control','candidate'];secrets.SystemRandom().shuffle(order);requests=[]
    for start in range(0,24,4):
        canvas=Image.new('RGB',(528,4*236+32),'white');draw=ImageDraw.Draw(canvas)
        for col,label in enumerate(('A','B','C')):draw.text((8+176*col,4),label,fill='black')
        for row,case in enumerate(p['requests'][start:start+4]):
            index=case['index'];si=p['visual_seed_indices'][index];y=32+236*row
            requests.append(dict(case=index,seed=p['seeds'][si],prompt=case['prompt'],targets=case['targets']))
            draw.text((8,y),f"case{index} seed{p['seeds'][si]}",fill='black')
            for line,text in enumerate(textwrap.wrap(case['prompt'],80)):draw.text((8,y+14+12*line),text,fill='black')
            for col,role in enumerate(order):
                pixels=torch.load(RUN/f'evaluation-{role}'/f'case-{index:02d}.pt',weights_only=True)['pixels'][si]
                array=((pixels+1)*127.5).round().byte().permute(1,2,0).numpy()
                canvas.paste(Image.fromarray(array).resize((144,144),Image.Resampling.NEAREST),(8+176*col,y+76))
        canvas.save(output/f'panel-{start//4+1}.png')
    write(output/'requests.json',dict(cases=requests,uncertain_is_failure=True,threshold=.7,human_review='pending'))
    write(output/'column-key.json',dict(zip(('A','B','C'),order)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('prepare','qualify','run','evaluate'))
    args=parser.parse_args();globals()[args.command]()
