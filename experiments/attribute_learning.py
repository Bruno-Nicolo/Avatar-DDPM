"""Test tiny-set attribute acquisition with exact inference prompts and varied clause order."""

import argparse
import hashlib
from collections import Counter
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import torch
from PIL import Image, ImageDraw

from avatar_diffusion import train as trainer
from avatar_diffusion.reference_model import ReferenceAttributeProbe as AttributeProbe
from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.evaluate_overfit import compare_targets
from avatar_diffusion.sample_conditional import load_reference_model as load_model, sample_prompt
from avatar_diffusion.training_metrics import prepare_batch
from experiments.caption_order import digest, reorder_caption
from experiments.caption_order_training import shuffle_batch

COLORS = (0, 3, 7, 10)
SHAPES = (0, 5)
PROTOCOL = Path('experiments/results/attribute-learning-protocol.json')


def select_targets(names, attributes, seed=42):
    """Choose one clear-face train image per color/shape cell, without pixel inspection."""
    rng = random.Random(seed)
    picked = []
    for color in COLORS:
        for shape in SHAPES:
            eligible = sorted(name for name in names if attributes[name]['face_color']==color
                              and attributes[name]['face_shape']==shape
                              and attributes[name]['glasses']==11 and attributes[name]['facial_hair']==14)
            if not eligible:
                raise ValueError(f'No clear-face training target for {(color,shape)}')
            picked.append(rng.choice(eligible))
    return sorted(picked)


def altered_attributes(attributes, field):
    """Contradict one evaluated attribute, leaving the other 17 values unchanged."""
    result = attributes.copy()
    values = COLORS if field=='face_color' else SHAPES if field=='face_shape' else None
    if values is None or attributes[field] not in values:
        raise ValueError('Unsupported attribute contradiction')
    result[field] = values[(values.index(attributes[field])+1)%len(values)]
    return result


def ordered_prompt(attributes,mode):
    """Return the requested variant directly; sampling performs no prompt normalization."""
    prompt = caption_from_attributes(attributes)
    return prompt if mode=='canonical' else reorder_caption(prompt,mode,seed=20261011)


def train(style,arguments):
    protocol = json.loads(PROTOCOL.read_text())
    for name,expected in protocol['source_sha256'].items():
        if digest(Path(name))!=expected:
            raise ValueError(f'Frozen source changed: {name}')
    args = trainer.build_parser().parse_args(arguments)
    if (not args.conditional or args.resume or args.steps!=8000 or args.batch_size!=8
            or not args.training_selection or digest(args.training_selection)!=protocol['selection_sha256']):
        raise ValueError('Use the frozen eight-image selection, batch eight, 8k updates from scratch')
    if style not in ('canonical','mixed') or args.output.exists():
        raise ValueError('Use a declared arm and a new output directory')
    args.output.mkdir(parents=True)
    (args.output/'experiment.json').write_text(json.dumps({**protocol,'style':style,'arguments':arguments},indent=2)+'\n')
    vocabulary = Vocabulary.load(args.vocab)
    step = 0
    def prepare_mixed(model,batch,device):
        nonlocal step
        if step==0:
            h = hashlib.sha256()
            for name,tensor in sorted(model.state_dict().items()):
                h.update(name.encode())
                h.update(tensor.detach().cpu().numpy().tobytes())
            batch_hash = lambda tensor: hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
            first = {'initial_model_sha256':h.hexdigest(),
                     'first_pixels_sha256':batch_hash(batch[0]),
                     'first_canonical_token_ids_sha256':batch_hash(batch[1]),
                     'global_torch_rng_sha256':batch_hash(torch.get_rng_state())}
            (args.output/'first-batch.json').write_text(json.dumps(first,indent=2)+'\n')
        changed = shuffle_batch(batch,vocabulary,args.seed,step) if style=='mixed' else batch
        step += 1
        return prepare_batch(model,changed,device)
    with patch.object(trainer,'prepare_batch',prepare_mixed):
        return trainer.train(args)


@torch.no_grad()
def contradiction_probe(model,vocabulary,targets,attributes,mode):
    """Compare fixed-corruption errors with only the color or shape claim contradicted."""
    contexts = {}
    for field in ('correct','face_color','face_shape'):
        prompts = [ordered_prompt(a if field=='correct' else altered_attributes(a,field),mode) for a in attributes]
        encoded = [vocabulary.encode(p) for p in prompts]
        ids = torch.stack([torch.from_numpy(p[0]) for p in encoded])
        valid = torch.stack([torch.from_numpy(p[1]) for p in encoded])
        contexts[field] = model.denoiser.encode_text(ids,valid)
    generator = torch.Generator().manual_seed(10042)
    noise = torch.randn(targets.shape,generator=generator)
    losses = {key:[] for key in contexts}
    for step in (10,30,50,70,90):
        timesteps = torch.full((len(targets),),step,dtype=torch.long)
        noisy = model.noisy_image(targets,timesteps,noise)
        for field,context in contexts.items():
            prediction = model.predict(noisy,timesteps,context)
            losses[field].append((prediction-noise).square().mean((1,2,3)))
    losses = {key:torch.stack(value).mean(0) for key,value in losses.items()}
    result = {'correct_mean_noise_mse':float(losses['correct'].mean())}
    for field in ('face_color','face_shape'):
        positive = int((losses[field]>losses['correct']).sum())
        ratio = float(losses[field].mean()/losses['correct'].mean())
        result[field] = {'wrong_mean_noise_mse':float(losses[field].mean()),
                         'wrong_to_correct_ratio':ratio,'targets_with_positive_increase':positive,
                         'per_target_correct':losses['correct'].tolist(),
                         'per_target_wrong':losses[field].tolist(),
                         'passed':ratio>=1.25 and positive>=6}
    return result


@torch.no_grad()
def evaluate(checkpoint,data_root,probe_path,output):
    if output.exists():
        raise ValueError('Use a new evaluation directory')
    protocol = json.loads(PROTOCOL.read_text())
    for name,expected in protocol['source_sha256'].items():
        if digest(Path(name))!=expected:
            raise ValueError(f'Frozen source changed: {name}')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model,vocabulary,saved = load_model(checkpoint)
    selection = json.loads(Path(protocol['selection']).read_text())
    if (saved['step']!=8000 or saved['training_images']!=selection['images']
            or saved['config']['manifest_sha256']!=selection['manifest_sha256']):
        raise ValueError('Checkpoint differs from the final frozen tiny-set experiment')
    targets = torch.stack([torch.from_numpy(load_normalized_image(data_root/name)) for name in saved['training_images']])
    attributes = [read_attributes((data_root/name).with_suffix('.csv')) for name in saved['training_images']]
    probe = AttributeProbe().eval()
    if digest(probe_path)!=protocol['probe_sha256']:
        raise ValueError('Use the frozen probe')
    probe.load_state_dict(torch.load(probe_path,map_location='cpu',weights_only=True)['model'])
    color,shape = probe(targets)
    real = {'color_accuracy':float((color.argmax(1)==torch.tensor([a['face_color'] for a in attributes])).float().mean()),
            'shape_accuracy':float((shape.argmax(1)==torch.tensor([a['face_shape'] for a in attributes])).float().mean())}
    output.mkdir(parents=True)
    result = {'checkpoint_sha256':digest(checkpoint),'protocol_sha256':digest(PROTOCOL),
              'training_images':saved['training_images'],'parameters':sum(p.numel() for p in model.parameters()),
              'steps':saved['step'],'examples_seen':saved['examples_seen'],
              'real_target_probe_accuracy':real,'modes':{},'limitation':protocol['limitations']}
    for mode in ('canonical','reverse','shuffle'):
        prompts = [ordered_prompt(a,mode) for a in attributes]
        for prompt in prompts:
            ids,valid = vocabulary.encode(prompt)
            assert 1 not in ids[valid]
        samples = torch.stack([sample_prompt(model,vocabulary,prompt,seed) for prompt in prompts for seed in range(8)])
        matches = compare_targets(samples,targets)
        nearest = sum(row['nearest_target']==i//8 for i,row in enumerate(matches['samples']))/64
        accepted = sum(row['nearest_target']==i//8 and row['matched'] for i,row in enumerate(matches['samples']))/64
        per_target = [sum(row['nearest_target']==i and row['matched'] for row in matches['samples'][8*i:8*i+8])
                      for i in range(8)]
        contradictory = contradiction_probe(model,vocabulary,targets,attributes,mode)
        edits = torch.stack([sample_prompt(model,vocabulary,ordered_prompt(altered_attributes(a,field),mode),seed)
                             for a in attributes for seed in (0,1) for field in ('face_color','face_shape')])
        edit_color,edit_shape = probe(edits)
        original_color,original_shape = probe(samples)
        edit_rows = []
        for i,a in enumerate(attributes):
            for seed in (0,1):
                offset=4*i+2*seed
                edit_rows.append({'target':i,'seed':seed,'requested':{field:a[field] for field in ('face_color','face_shape')},
                                  'edited_color':altered_attributes(a,'face_color')['face_color'],
                                  'edited_shape':altered_attributes(a,'face_shape')['face_shape'],
                                  'original_predicted_color':int(original_color[8*i+seed].argmax()),
                                  'original_predicted_shape':int(original_shape[8*i+seed].argmax()),
                                  'color_edit_predicted_color':int(edit_color[offset].argmax()),
                                  'color_edit_predicted_shape':int(edit_shape[offset].argmax()),
                                  'shape_edit_predicted_color':int(edit_color[offset+1].argmax()),
                                  'shape_edit_predicted_shape':int(edit_shape[offset+1].argmax())})
        result['modes'][mode] = {'prompts':prompts,'nearest_target_accuracy':nearest,
                               'accepted_target_accuracy':accepted,'accepted_counts_per_target':per_target,
                               'contradiction_probe':contradictory,
                               'acquisition_passed':nearest>=.95 and accepted>=.90 and min(per_target)>=6
                               and all(contradictory[field]['passed'] for field in ('face_color','face_shape')),
                               'target_matches':matches,'edit_rows':edit_rows}
        torch.save(samples,output/f'{mode}-samples.pt')
        torch.save(edits,output/f'{mode}-edits.pt')
        # All eight target rows and the first two declared seeds, without visual selection.
        sheet = Image.new('RGB',(7*100,8*124+20),'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((2,2),'Target | s0 original / color / shape | s1 original / color / shape',fill='black')
        for i,target in enumerate(targets):
            sequence = [target]
            for seed in (0,1):
                offset=4*i+2*seed
                sequence.extend((samples[8*i+seed],edits[offset],edits[offset+1]))
            for col,image in enumerate(sequence):
                pixels=((image.clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()
                sheet.paste(Image.fromarray(pixels).resize((96,96),Image.Resampling.NEAREST),(col*100,20+i*124))
            draw.text((2,20+i*124+98),f'Target {i}: c{attributes[i]["face_color"]}, shape{attributes[i]["face_shape"]}',fill='black')
        sheet.save(output/f'{mode}-edits.png')
        print(json.dumps({'mode':mode,'nearest':nearest,'accepted':accepted,'per_target':per_target,
                          'contradictions':contradictory,'passed':result['modes'][mode]['acquisition_passed']},indent=2),flush=True)
    result['all_orders_acquisition_passed'] = all(m['acquisition_passed'] for m in result['modes'].values())
    result['promotion'] = False
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    action = sys.argv[1]
    if action=='train':
        train(sys.argv[2],sys.argv[3:])
    elif action=='evaluate':
        parser=argparse.ArgumentParser(description=__doc__)
        for name in ('checkpoint','data-root','probe','output'):
            parser.add_argument('--'+name,type=Path,required=True)
        args=parser.parse_args(sys.argv[2:])
        evaluate(args.checkpoint,args.data_root,args.probe,args.output)
    else:
        raise ValueError('Use train or evaluate')


if __name__=='__main__':
    main()
