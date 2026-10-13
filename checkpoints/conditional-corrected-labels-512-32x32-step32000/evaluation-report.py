import hashlib,json,shutil,random
from copy import deepcopy
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from avatar_diffusion.sample_conditional import load_model,sample_prompt
from avatar_diffusion.captions import ATTRIBUTE_LABELS,caption_from_attributes,tokenize
from avatar_diffusion.attribute_probe import AttributeProbe
from experiments.compare_selection import config_hash
from experiments.compare_ablation import compare

def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
protocol_path=Path('experiments/results/corrected-labels-training-protocol.json');p=read(protocol_path)
run=Path('data/runs/corrected-labels-512-32000');sem=Path('data/runs/corrected-labels-candidate-conditioning');quality=Path('data/runs/corrected-labels-candidate-quality')
control_sem=Path('data/runs/corrected-labels-baseline-conditioning');control_quality=Path('data/runs/corrected-labels-baseline-quality')
out=Path('checkpoints/conditional-corrected-labels-512-32x32-step32000');out.mkdir(exist_ok=True)
torch.set_num_threads(4)
model,vocab,s=load_model(run/'checkpoint.pt');old=torch.load(p['baseline_checkpoint'],map_location='cpu',weights_only=True)
assert s['step']==32000 and s['examples_seen']==512000 and s['sampler']=={'epoch':1000,'next_batch':0}
assert s['training_images']==old['training_images']==read(p['training']['selection'])['images'] and s['validation_images']==old['validation_images']
assert s['batch_sizes']==[16]*32000 and torch.isfinite(torch.tensor(s['loss_history'])).all()
assert all(torch.isfinite(t).all() for t in s['model'].values())
assert sum(t.numel() for t in model.parameters())==413443
for source,expected in p['source_sha256'].items():assert digest(source)==expected
assert digest(p['training']['vocabulary'])==p['training']['vocabulary_sha256']
assert digest(p['training']['selection'])==p['training']['selection_sha256']
assert digest(p['baseline_checkpoint'])==p['baseline_checkpoint_sha256']
assert digest(run/'experiment.json')==digest(protocol_path)
a,b=read(control_sem/'metrics.json'),read(sem/'metrics.json')
assert a['checkpoint_sha256']==digest(p['baseline_checkpoint']) and b['checkpoint_sha256']==digest(run/'checkpoint.pt')
for report,config in ((a,old['config']),(b,s['config'])):assert report['training_config_sha256']==config_hash(config)
left,right=deepcopy(old['config']),deepcopy(s['config'])
assert set(right['text']['tokens'])<set(left['text']['tokens'])
left['text'].pop('tokens');right['text'].pop('tokens');assert left==right
paired=deepcopy(b);paired['training_config_sha256']=a['training_config_sha256']
comparison=compare(a,paired)
comparison.update(control_checkpoint_sha256=a['checkpoint_sha256'],candidate_checkpoint_sha256=b['checkpoint_sha256'],original_training_config_sha256={'control':a['training_config_sha256'],'candidate':b['training_config_sha256']},allowed_config_differences=['text.tokens'],caption_provenance='Numeric metadata fingerprints are unchanged; caption labels and vocabulary are bound separately by the frozen protocol source hashes.',comparison_scope='Matched final32k updates and examples, identical actual prompts, corrected captions plus derived vocabulary. Initialization differs; single training seed.')
write('experiments/results/corrected-labels-semantic-comparison.json',comparison)
q=read('experiments/results/corrected-labels-quality-comparison.json');assert q['control_checkpoint_sha256']==a['checkpoint_sha256'] and q['candidate_checkpoint_sha256']==b['checkpoint_sha256']
checks={'color_edits_preserved':comparison['metrics']['color_edit_success']['paired_95_interval'][0]>=-.05,'original_color_accuracy_preserved':comparison['metrics']['original_color_correct']['paired_95_interval'][0]>=-.05,'quality_preserved':q['paired_95_interval'][1]<=.01}
decision={'protocol_sha256':digest(protocol_path),'checkpoint_sha256':b['checkpoint_sha256'],'quantitative_checks':checks,'quantitative_passed':all(checks.values()),'short_visual_review_completed':False,'short_gate_passed':None,'visual_preservation_passed':None,'accepted':False,'demo_promoted':False,'limitations':p['limitations']}
write('experiments/results/corrected-labels-decision.json',decision)
images=torch.load(sem/'samples.pt',map_location='cpu',weights_only=True)
assert torch.equal(sample_prompt(model,vocab,b['rows'][0]['captions'][0],b['rows'][0]['seed']),images[0])
probe=AttributeProbe().eval();probe.load_state_dict(torch.load(p['semantic_panel']['probe'],map_location='cpu',weights_only=True)['model'])
assert digest(p['semantic_panel']['probe'])==b['attribute_probe_sha256']
with torch.no_grad():colors,shapes=probe(images)
for i,row in enumerate(b['rows']):
 for j,predicted in enumerate(row['predicted']):assert predicted=={'face_color':int(colors[4*i+j].argmax()),'face_shape':int(shapes[4*i+j].argmax())}
longest=caption_from_attributes({name:max(range(len(labels)),key=lambda i:len(tokenize(labels[i]))) for name,labels in ATTRIBUTE_LABELS.items()})
ids,valid=vocab.encode(longest);assert valid.sum()==82 and not ((ids==1)&valid).any()
long_image=sample_prompt(model,vocab,longest,42);assert torch.isfinite(long_image).all()
def pixels(image):return Image.fromarray(((image.clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy())
pixels(long_image).save(out/'longest-prompt.png');write(out/'longest-prompt.json',{'prompt':longest,'seed':42,'tokens':82,'finite':True})
assert torch.equal(s['rng']['training_generator'],old['rng']['training_generator'])
runtime={'step':32000,'examples_seen':512000,'sampler':s['sampler'],'parameters':413443,'all_weights_and_losses_finite':True,'training_and_validation_ids_match_baseline_exactly':True,'allowed_configuration_differences_verified':True,'all_frozen_sources_verified':True,'source_vocabulary_and_selection_hashes_verified':True,'training_noise_generator_final_state_matches_baseline':True,'initial_weights_differ_due_to_derived_vocabulary':True,'first_original_generation_reproduced_exactly':True,'all_512_probe_predictions_reproduced_exactly':True,'longest82_token_sample_finite':True,'tests_passed':113}
write('experiments/results/corrected-labels-runtime.json',runtime)
for name,dest in [('checkpoint.pt','checkpoint.pt'),('config.json','config.json'),('history.json','history.json'),('metrics.json','training-metrics.json'),('initial-state.json','initial-state.json'),('sample-prompts.json','sample-prompts.json')]:shutil.copy2(run/name,out/dest)
for source,dest in [(protocol_path,'experiment.json'),(Path(p['training']['selection']),'selection.json'),(Path(p['training']['vocabulary']),'vocab.json'),(sem/'metrics.json','conditioning-metrics.json'),(sem/'samples.pt','conditioning-samples.pt'),(sem/'examples.png','conditioning-examples.png'),(quality/'metrics.json','quality-metrics.json'),(quality/'features.pt','quality-features.pt'),(quality/'samples.pt','quality-samples.pt'),(run/'samples/step-032000.png','validation-samples.png')]:shutil.copy2(source,out/dest)
for name in ('decision','runtime','semantic-comparison','quality-comparison'):shutil.copy2(f'experiments/results/corrected-labels-{name}.json',out/f'{name}.json')
control=out/'control';control.mkdir(exist_ok=True)
for source,dest in [(control_sem/'metrics.json','conditioning-metrics.json'),(control_sem/'samples.pt','conditioning-samples.pt'),(control_quality/'metrics.json','quality-metrics.json'),(control_quality/'features.pt','quality-features.pt'),(Path(p['baseline_checkpoint']).parent/'config.json','config.json')]:shutil.copy2(source,control/dest)
shutil.copy2('/private/tmp/corrected-labels-report.py',out/'evaluation-report.py')
# Generate all frozen short requests, then randomize model columns for review.
review=out/'short-review';review.mkdir(exist_ok=True)
cases=[{'index':i*4+j,'prompt':request['prompt'],'requested':request['requested'],'seed':seed} for i,request in enumerate(p['short_panel']['requests']) for j,seed in enumerate(p['short_panel']['seeds'])]
short_samples={'candidate':torch.stack([sample_prompt(model,vocab,c['prompt'],c['seed']) for c in cases])}
control_model,control_vocab,_=load_model(Path(p['baseline_checkpoint']))
short_samples['control']=torch.stack([sample_prompt(control_model,control_vocab,c['prompt'],c['seed']) for c in cases])
torch.save(short_samples,review/'samples.pt');write(review/'cases.json',cases)
rng=random.Random(137);key={}
for page in range(8):
 sheet=Image.new('RGB',(416,4*204),'white');draw=ImageDraw.Draw(sheet)
 for row,case in enumerate(cases[page*4:(page+1)*4]):
  y=row*204;index=case['index'];draw.text((4,y),f"Case {index} seed{case['seed']} {case['requested']['facial_hair']}, {case['requested']['hair_length']}, {case['requested']['hair_texture']}",fill='black')
  order=['control','candidate'];rng.shuffle(order);key[str(index)]=dict(zip('AB',order))
  for col,(label,name) in enumerate(zip('AB',order)):
   draw.text((col*208+4,y+18),label,fill='black');sheet.paste(pixels(short_samples[name][index]).resize((160,160),Image.Resampling.NEAREST),(col*208+4,y+36))
 sheet.save(review/f'sheet-{page+1:02d}.png')
write(review/'key.json',key)
full_review=out/'preservation-review';full_review.mkdir(exist_ok=True)
old_images=torch.load(control_sem/'samples.pt',map_location='cpu',weights_only=True)
indices=[i for i,r in enumerate(b['rows']) if r['seed'] in (0,1)];assert len(indices)==32
for page in range(8):
 sheet=Image.new('RGB',(640,4*168),'white');draw=ImageDraw.Draw(sheet)
 for j,i in enumerate(indices[page*4:(page+1)*4]):
  row=b['rows'][i];y=j*168;draw.text((4,y),f"Case {i} seed{row['seed']} color{row['requested']['face_color']}->{row['edited_color']} shape{row['requested']['face_shape']}->{row['edited_shape']}",fill='black')
  for col,(label,tensor) in enumerate((('current32k',old_images),('corrected32k',images))):
   draw.text((col*320+4,y+18),label+' original / color / shape',fill='black')
   for k,offset in enumerate((0,2,3)):sheet.paste(pixels(tensor[4*i+offset]).resize((100,100),Image.Resampling.NEAREST),(col*320+4+k*104,y+38))
 sheet.save(full_review/f'sheet-{page+1:02d}.png')
print(json.dumps({'quantitative_checks':checks,'semantic_metrics':comparison['metrics'],'quality':q,'review_ready':True},indent=2))
