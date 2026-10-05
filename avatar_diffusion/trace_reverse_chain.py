"""Observe unchanged reverse chains for the frozen original/color/shape prompt triplets."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.evaluate_shape_visual import _image
from avatar_diffusion.sample_conditional import load_model, sample_prompt


@torch.no_grad()
def trace_prompt(model, vocabulary, prompt, seed, steps):
    """Capture actual denoiser calls inside the production sampler and always remove the hook."""
    snapshots = {}

    def capture(module, inputs, prediction):
        image, times = inputs[:2]
        step = int(times[0])
        if step in steps:
            alpha = model.cumulative_alphas[step]
            x0 = ((image - (1-alpha).sqrt()*prediction) / alpha.sqrt()).clamp(-1,1)
            snapshots[step] = {'latent': image[0].detach().clone(),
                               'epsilon': prediction[0].detach().clone(),
                               'x0': x0[0].detach().clone()}

    handle = model.denoiser.register_forward_hook(capture)
    try:
        final = sample_prompt(model, vocabulary, prompt, seed)
    finally:
        handle.remove()
    if set(snapshots) != set(steps):
        raise ValueError('Sampler did not visit every declared timestep')
    return final, {key: torch.stack([snapshots[step][key] for step in steps])
                   for key in ('latent', 'epsilon', 'x0')}


def delta(first, second):
    """RMS difference per leading index, retaining the three trailing image axes."""
    return (first-second).square().mean((-3,-2,-1)).sqrt()


def summarize(traces, finals, steps):
    """Compare shared-noise trajectories; epsilon differences also reflect divergent inputs."""
    rows = []
    for level, step in enumerate(steps):
        row = {'timestep': step, 'edits': {}}
        for variant, kind in ((1, 'color'), (2, 'shape')):
            values = {key: delta(tensor[:,:,0,level], tensor[:,:,variant,level])
                      for key,tensor in traces.items()}
            row['edits'][kind] = {'latent_delta_rms': values['latent'].mean().item(),
                                 'epsilon_delta_rms': values['epsilon'].mean().item(),
                                 'clipped_x0_rgb_delta_rmse': (values['x0']/2).mean().item(),
                                 'per_prompt_seed_clipped_x0_rgb_delta_rmse': (values['x0']/2).tolist()}
        row['original_seed_change_x0_rgb_rmse'] = (delta(traces['x0'][:,0,0,level],traces['x0'][:,1,0,level])/2).mean().item()
        rows.append(row)
    final = {kind: (delta(finals[:,:,0], finals[:,:,variant])/2).mean().item()
             for variant,kind in ((1,'color'),(2,'shape'))}
    return {'levels': rows, 'final_rgb_edit_rmse': final,
            'final_original_seed_change_rgb_rmse': (delta(finals[:,0,0],finals[:,1,0])/2).mean().item()}


def save_grids(x0, steps, output):
    """Render every case/seed/variant across all recorded reconstruction levels."""
    for index in range(len(x0)):
        for seed in (0,1):
            sheet = Image.new('RGB',(len(steps)*104,3*120+24),'white')
            draw = ImageDraw.Draw(sheet)
            for row,kind in enumerate(('original','color','shape')):
                draw.text((4,24+row*120),kind,fill='black')
                for col,step in enumerate(steps):
                    if row==0:
                        draw.text((col*104+4,4),f't={step}',fill='black')
                    sheet.paste(_image(x0[index,seed,row,col]),(col*104+4,44+row*120))
            sheet.save(output/f'x0-p{index}-seed{seed}.png')


@torch.no_grad()
def trace(checkpoint, selection_path, reference_samples, output):
    """Trace the exact frozen validation sample set and verify its unchanged final tensors."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    selection = json.loads(selection_path.read_text())
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != selection['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from frozen prompt selection')
    model,vocabulary,saved = load_model(checkpoint)
    cases = selection['cases']
    if (selection['split']!='validation' or len(cases)!=8 or len({row['image'] for row in cases})!=8
            or not {row['image'] for row in cases} <= set(saved['validation_images'])
            or selection['generation_seeds'] != [0,1] or selection['sample_order'] != ['original','color','shape']):
        raise ValueError('Require the declared validation cases, seeds and variants')
    steps = [99,90,70,50,30,10,0]
    if len(model.betas)!=100:
        raise ValueError('This fixed trace requires the 100-step schedule')
    output.mkdir(parents=True,exist_ok=True)
    protocol = {'checkpoint_sha256':checkpoint_hash,
                'selection_sha256':hashlib.sha256(selection_path.read_bytes()).hexdigest(),
                'reference_samples_sha256':hashlib.sha256(reference_samples.read_bytes()).hexdigest(),
                'timesteps':steps,'seeds':[0,1],'variants':['original','color','shape'],
                'cases':[row['image'] for row in cases],'sampler':'unchanged DDPM.sample observed by a forward hook',
                'updates_added':0,'semantic_accuracy_measured':False}
    path=output/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=protocol:
        raise ValueError('Output contains another trace protocol')
    path.write_text(json.dumps(protocol,indent=2)+'\n')
    finals, traces = [], {key:[] for key in ('latent','epsilon','x0')}
    for case in cases:
        case_finals,case_traces=[],{key:[] for key in traces}
        for seed in (0,1):
            seed_finals,seed_traces=[],{key:[] for key in traces}
            for kind in protocol['variants']:
                final,snapshots=trace_prompt(model,vocabulary,case['prompts'][kind],seed,steps)
                seed_finals.append(final)
                for key in traces:
                    seed_traces[key].append(snapshots[key])
            case_finals.append(torch.stack(seed_finals))
            for key in traces:
                case_traces[key].append(torch.stack(seed_traces[key]))
        finals.append(torch.stack(case_finals))
        for key in traces:
            traces[key].append(torch.stack(case_traces[key]))
        print(f"traced {case['id']}",flush=True)
    finals=torch.stack(finals)
    traces={key:torch.stack(values) for key,values in traces.items()}
    reference=torch.load(reference_samples,weights_only=True,map_location='cpu')
    if not torch.equal(finals,reference):
        raise ValueError('Observed sampling differs from the previous final sample tensors')
    if not all(torch.isfinite(tensor).all() for tensor in traces.values()):
        raise ValueError('Non-finite reverse-chain trace')
    if not torch.equal(traces['latent'][:,:,0,0],traces['latent'][:,:,1,0]) or not torch.equal(traces['latent'][:,:,0,0],traces['latent'][:,:,2,0]):
        raise ValueError('Caption variants must start from identical seeded noise')
    metrics={'final_samples_identical':True,**summarize(traces,finals,steps)}
    torch.save({'finals':finals,**traces},output/'trace.pt')
    save_grids(traces['x0'],steps,output)
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=checkpoint_hash:
        raise ValueError('Checkpoint changed during tracing')
    print(json.dumps(metrics,indent=2))
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--reference-samples',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    trace(args.checkpoint,args.selection,args.reference_samples,args.output)


if __name__=='__main__':
    main()
