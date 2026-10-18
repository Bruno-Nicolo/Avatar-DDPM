"""Evaluate declared short English requests with coarse attributes and exact inference text."""
import json
import secrets
import textwrap
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from avatar_diffusion.attribute_conditioning import SemanticProbe, LABELS
from avatar_diffusion.reproducibility import configure
from avatar_diffusion.sample_conditional import load_model, load_reference_model, sample_prompt
from experiments.evaluate_practical_conditioning import ROOT, FIELDS, digest, write, predict, groups

RUN = ROOT / 'data/runs/short-practical-conditioning-70'
PROTOCOL = ROOT / 'experiments/results/short-practical-conditioning-70-protocol.json'


def requests():
    """Declare32 three-clause requests, including complementary and mixed attribute groups."""
    cases = []
    def add(group, clauses):
        # These are the declared evaluation texts; inference never reorders or expands them.
        cases.append(dict(index=len(cases), group=group,
                          prompt='a cartoon avatar with ' + ', '.join(c[1] for c in clauses) + '.',
                          targets={c[0]:c[2] for c in clauses}))
    shape = ['a round face','an oval face','a narrow face','a pointed face','a broad face','an angular face','a rounded oval face','a round face']
    color = ['deep brown skin','dark brown skin','medium brown skin','warm brown skin','golden tan skin','light tan skin','peach skin','fair beige skin',
             'light beige skin','pale peach skin','very pale skin','deep brown skin','medium brown skin','golden tan skin','peach skin','light beige skin']
    hair_color = ['pale blond hair','golden blond hair','copper hair','auburn hair','honey blond hair','chestnut brown hair','dark brown hair','black hair',
                  'slate gray hair','silver white hair','pale blond hair','golden blond hair','copper hair','auburn hair','dark brown hair','black hair']
    hair_a = [('long hair','long'),('short hair','short'),('a bald head','absent'),('a bald head','absent'),
              ('long straight hair','long'),('short side swept hair','short'),('a bald head','absent'),('a bald head','absent')]
    hair_d = [('long hair','long'),('short hair','short'),('long wavy hair','long'),('a close buzz cut','short'),
              ('long straight hair','long'),('short side swept hair','short'),('long wavy hair','long'),('a close buzz cut','short')]
    for i in range(8):
        beard=('with facial hair' if i in (0,4) else 'a full beard') if i%2==0 else 'no facial hair'
        clauses=[('face_shape',shape[i],shape[i]),('facial_hair',beard,'present' if i%2==0 else 'absent'),('hair',*hair_a[i])]
        if i%2:clauses=clauses[::-1]
        add('covered_shape_hair_beard',clauses)
    for i in range(8):
        glasses=('with glasses' if i in (0,4) else 'thin framed glasses') if i%2==0 else 'no glasses'
        clauses=[('face_color',color[i],color[i]),('hair_color',hair_color[i],hair_color[i]),('glasses',glasses,'present' if i%2==0 else 'absent')]
        if i%2:clauses=clauses[::-1]
        add('covered_colors_glasses',clauses)
    for i in range(8):
        glasses=('with glasses' if i in (1,5) else 'thin framed glasses') if i%2 else 'no glasses'
        clauses=[('face_shape',shape[i],shape[i]),('face_color',color[i+8],color[i+8]),('glasses',glasses,'present' if i%2 else 'absent')]
        if i%2:clauses=[clauses[1],clauses[2],clauses[0]]
        add('mixed_shape_skin_glasses',clauses)
    for i in range(8):
        beard=('with facial hair' if i in (1,5) else 'a full beard') if i%2 else 'no facial hair'
        clauses=[('hair',*hair_d[i]),('hair_color',hair_color[i+8],hair_color[i+8]),('facial_hair',beard,'present' if i%2 else 'absent')]
        if i%2:clauses=[clauses[1],clauses[2],clauses[0]]
        add('mixed_hair_color_beard',clauses)
    return cases


def verify(protocol):
    for name, expected in protocol['sha256'].items():
        if digest(ROOT/name)!=expected:raise ValueError('Short evaluation provenance differs: '+name)


def summarize(rows):
    """Report requested-attribute accuracy with prompt-cluster uncertainty, not image independence."""
    result={}
    for field in FIELDS:
        selected=[r for r in rows if field in r['targets']]
        indices=sorted({r['case'] for r in selected})
        values=np.array([np.mean([r['correct'][field] for r in selected if r['case']==i]) for i in indices])
        draws=np.random.default_rng(42).integers(0,len(values),(2000,len(values)))
        result[field]=dict(correct=sum(r['correct'][field] for r in selected),total=len(selected),accuracy=float(values.mean()),
                           prompt_cluster95=np.quantile(values[draws].mean(1),[.025,.975]).tolist(),
                           by_target={c:dict(correct=sum(r['correct'][field] for r in selected if r['targets'][field]==c),
                                             total=sum(r['targets'][field]==c for r in selected)) for c in sorted({r['targets'][field] for r in selected})},
                           by_group={g:float(np.mean([r['correct'][field] for r in selected if r['group']==g])) for g in sorted({r['group'] for r in selected})})
    return result


@torch.no_grad()
def evaluate(role, protocol, judge, teacher):
    model,vocab,_=(load_reference_model if role=='demo' else load_model)(ROOT/protocol['checkpoints'][role])
    rows=[]
    for request in protocol['requests']:
        output=RUN/role/f"case-{request['index']:02d}.pt"
        if output.exists():
            saved=torch.load(output,weights_only=True)
            if saved['request']!=request or saved['protocol_sha256']!=digest(PROTOCOL):raise ValueError('Short cache differs')
        else:
            if (vocab.encode(request['prompt'])[0]==1).any():raise ValueError('Unknown token in exact short request')
            pixels=torch.stack([sample_prompt(model,vocab,request['prompt'],s) for s in protocol['seeds']])
            logits=judge(pixels);auxiliary=teacher(pixels)
            saved=dict(request=request,protocol_sha256=digest(PROTOCOL),pixels=pixels,
                       predicted={f:predict(logits,f) for f in FIELDS},teacher_predicted={f:predict(auxiliary,f) for f in FIELDS})
            temporary=output.with_suffix('.tmp');torch.save(saved,temporary);temporary.replace(output)
        for index,seed in enumerate(protocol['seeds']):
            actual={f:saved['predicted'][f][index] for f in request['targets']}
            rows.append(dict(case=request['index'],group=request['group'],prompt=request['prompt'],seed=seed,
                             targets=request['targets'],predicted=actual,
                             correct={f:actual[f]==c for f,c in request['targets'].items()},
                             teacher_predicted={f:saved['teacher_predicted'][f][index] for f in request['targets']},
                             teacher_agrees={f:saved['teacher_predicted'][f][index]==actual[f] for f in request['targets']}))
        write(RUN/'status.json',dict(stage='evaluating',role=role,completed_prompts=request['index']+1,total_prompts=len(protocol['requests']),demo_changed=False))
        print(role,request['index']+1,'/',len(protocol['requests']),flush=True)
    metrics=summarize(rows)
    result=dict(role=role,metrics=metrics,joint_requested_accuracy=float(np.mean([all(r['correct'].values()) for r in rows])),
                teacher_agreement={f:float(np.mean([r['teacher_agrees'][f] for r in rows if f in r['targets']])) for f in FIELDS},
                all_six_at_least_70=all(m['accuracy']>=.7 for m in metrics.values()),rows=rows,
                protocol_sha256=digest(PROTOCOL),checkpoint_sha256=digest(ROOT/protocol['checkpoints'][role]))
    write(RUN/role/'metrics.json',result)
    return result


def render_review(protocol):
    """Conceal model identities until all preselected visual ratings are recorded."""
    output=RUN/'visual-review';output.mkdir(exist_ok=False)
    order=['demo','candidate'];secrets.SystemRandom().shuffle(order)
    selected=[]
    for start in range(0,32,4):
        canvas=Image.new('RGB',(352,4*228+32),'white');draw=ImageDraw.Draw(canvas)
        draw.text((8,4),'A',fill='black');draw.text((184,4),'B',fill='black')
        for row,request in enumerate(protocol['requests'][start:start+4]):
            index=request['index'];si=protocol['visual_seed_indices'][index];y=32+228*row
            selected.append(dict(case=index,seed=protocol['seeds'][si],prompt=request['prompt'],targets=request['targets']))
            draw.text((8,y),f"case{index} seed{protocol['seeds'][si]}",fill='black')
            for line,text in enumerate(textwrap.wrap(request['prompt'],52)):draw.text((8,y+14+line*12),text,fill='black')
            for column,role in enumerate(order):
                pixels=torch.load(RUN/role/f'case-{index:02d}.pt',weights_only=True)['pixels'][si]
                array=((pixels+1)*127.5).round().byte().permute(1,2,0).numpy()
                canvas.paste(Image.fromarray(array).resize((144,144),Image.Resampling.NEAREST),(8+column*176,y+72))
        canvas.save(output/f'panel-{start//4+1}.png')
    write(output/'requests.json',dict(cases=selected,uncertain_is_failure=True,threshold=.7,reviewer='assistant exploratory; human review pending'))
    write(output/'column-key.json',dict(zip(('A','B'),order)))


def main():
    configure(42,4)
    protocol=json.loads(PROTOCOL.read_text());verify(protocol)
    classifiers=[]
    for role in ('judge','teacher'):
        saved=torch.load(ROOT/protocol[role],weights_only=True)
        expected='semantic_evaluation_judge' if role=='judge' else 'semantic_training_teacher'
        if saved['role']!=expected or saved['labels']!=LABELS:raise ValueError('Classifier role/schema differs')
        model=SemanticProbe().eval();model.load_state_dict(saved['model']);classifiers.append(model)
    results={}
    for role in ('demo','candidate'):
        verify(protocol);(RUN/role).mkdir(exist_ok=True);results[role]=evaluate(role,protocol,*classifiers)
    write(RUN/'automatic-comparison.json',dict(models={r:{k:v for k,v in d.items() if k!='rows'} for r,d in results.items()},
          human_review='pending',visual_review='pending',demo_changed=False))
    if not (RUN/'visual-review').exists():render_review(protocol)
    write(RUN/'status.json',dict(stage='automatic_complete_visual_pending',demo_changed=False))


if __name__=='__main__':main()
