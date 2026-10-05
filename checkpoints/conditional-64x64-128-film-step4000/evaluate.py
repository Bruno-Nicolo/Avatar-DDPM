"""Compare the final FiLM intervention with its frozen attention-only control."""

import copy
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.evaluate_conditioning import validation_caption_effect
from avatar_diffusion.evaluate_prompt_edits import evaluate as evaluate_edits
from avatar_diffusion.evaluate_shape_visual import _image
from avatar_diffusion.sample_conditional import load_model, sample_prompt


def verify_match(saved, control):
    """Permit only the declared conditioning difference under equal data and update budgets."""
    configs = [copy.deepcopy(snapshot['config']) for snapshot in (control, saved)]
    modes = [config['text'].pop('conditioning') for config in configs]
    if configs[0] != configs[1] or modes != ['cross_attention_16x16', 'cross_attention_16x16_film_32x64']:
        raise ValueError('Configurations must differ only by the declared FiLM conditioning')
    for key in ('step', 'examples_seen', 'training_images', 'validation_images', 'sampler', 'batch_sizes'):
        if saved[key] != control[key]:
            raise ValueError(f'Control and intervention differ: {key}')
    if not torch.equal(saved['rng']['training_generator'], control['rng']['training_generator']):
        raise ValueError('Training-noise consumption differs')
    if saved['step'] != 4000 or saved['examples_seen'] != 16000:
        raise ValueError('Use the final predeclared update budget')


def compare_pilot(artifact, datasets, control_samples, variant_samples):
    """Render every original train/validation sample for both models and both seeds."""
    for split_index, split in enumerate(('train', 'validation')):
        for start in (0, 4):
            sheet = Image.new('RGB', (5*104, 40+4*120), 'white')
            draw = ImageDraw.Draw(sheet)
            for col, title in enumerate(('source', 'control s0', 'FiLM s0', 'control s1', 'FiLM s1')):
                draw.text((col*104+4, 8), title, fill='black')
            for row, index in enumerate(range(start, start+4)):
                offset = (split_index*8+index)*2
                cells = [datasets[split][index][0], control_samples[offset], variant_samples[offset],
                         control_samples[offset+1], variant_samples[offset+1]]
                for col, image in enumerate(cells):
                    sheet.paste(_image(image), (col*104+4, 40+row*120))
                draw.text((4, 40+row*120+98), f'{split} {index}', fill='black')
            sheet.save(artifact/f'comparison-{split}-{start:02d}-{start+3:02d}.png')


def compare_edits(artifact, selection, control_samples, variant_samples, datasets):
    """Show every fixed original/color/shape pair for both models at each seed."""
    for seed in (0, 1):
        for start in (0, 4):
            sheet = Image.new('RGB', (7*104, 40+4*132), 'white')
            draw = ImageDraw.Draw(sheet)
            for col, title in enumerate(('source', 'ctl orig', 'FiLM orig', 'ctl color', 'FiLM color', 'ctl shape', 'FiLM shape')):
                draw.text((col*104+4, 8), title, fill='black')
            for row, index in enumerate(range(start, start+4)):
                case = selection['cases'][index]
                top = 40+row*132
                draw.text((4, top), f"{case['id']} s{seed}: color {case['attributes']['original']['face_color']} -> {case['attributes']['color']['face_color']}; shape {case['attributes']['original']['face_shape']} -> {case['attributes']['shape']['face_shape']}", fill='black')
                cells = [datasets['validation'][index][0]]
                for variant in range(3):
                    cells.extend((control_samples[index, seed, variant], variant_samples[index, seed, variant]))
                for col, image in enumerate(cells):
                    sheet.paste(_image(image), (col*104+4, top+24))
            sheet.save(artifact/f'comparison-edits-seed{seed}-{start:02d}-{start+3:02d}.png')


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    artifact = Path(__file__).resolve().parent
    protocol = json.loads((artifact/'protocol.json').read_text())
    control_dir = artifact.parent/'conditional-64x64-128-pilot-step4000'
    edit_dir = artifact.parent/'conditional-64x64-128-prompt-edits-step4000'
    for path, key in ((control_dir/'checkpoint.pt', 'control_checkpoint_sha256'),
                      (control_dir/'pilot-metrics.json', 'control_pilot_metrics_sha256'),
                      (edit_dir/'selection.json', 'control_edit_selection_sha256'),
                      (edit_dir/'metrics.json', 'control_edit_metrics_sha256')):
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol[key]:
            raise ValueError('Frozen control artifact changed')
    model, vocabulary, saved = load_model(artifact/'checkpoint.pt')
    control = torch.load(control_dir/'checkpoint.pt', weights_only=True, map_location='cpu')
    verify_match(saved, control)
    if saved['config']['manifest_sha256'] != hashlib.sha256((artifact/'manifest.json').read_bytes()).hexdigest():
        raise ValueError('Intervention manifest differs')
    datasets = {split: AvatarDataset(artifact/'manifest.json', Path('data/raw/cartoonset10k'), split, vocabulary=vocabulary)
                for split in ('train', 'validation')}
    effects = {split: validation_caption_effect(model, dataset, 10042) for split, dataset in datasets.items()}
    edit_metrics = evaluate_edits(artifact/'checkpoint.pt', artifact/'manifest.json', Path('data/raw/cartoonset10k'), artifact/'edits')
    selection = json.loads((artifact/'edits/selection.json').read_text())
    reference_selection = json.loads((edit_dir/'selection.json').read_text())
    for key in ('manifest_sha256', 'cases', 'sources', 'generation_seeds', 'sample_order', 'color_edit', 'shape_edit'):
        if selection[key] != reference_selection[key]:
            raise ValueError(f'Edited evaluation differs: {key}')
    edits = torch.load(artifact/'edits/samples.pt', weights_only=True, map_location='cpu')
    training_samples = torch.stack([sample_prompt(model, vocabulary, datasets['train'].captions[index], seed)
                                    for index in range(8) for seed in (0, 1)])
    samples = torch.cat((training_samples, edits[:, :, 0].reshape(16, 3, 64, 64)))
    if samples.shape != (32, 3, 64, 64) or not torch.isfinite(samples).all():
        raise ValueError('Expected all 32 finite original samples')
    reference = json.loads((control_dir/'pilot-metrics.json').read_text())
    rows = [{'split': split, 'image': data.names[index], 'prompt': data.captions[index], 'seeds': [0, 1]}
            for split, data in datasets.items() for index in range(8)]
    for row, previous in zip(rows, reference['rows']):
        if any(row[key] != previous[key] for key in row):
            raise ValueError('Original pilot prompt selection differs')
    metrics = {'checkpoint_sha256': hashlib.sha256((artifact/'checkpoint.pt').read_bytes()).hexdigest(),
               'training_configurations_match_except_conditioning': True,
               'training_noise_generator_states_match': True,
               'final_step': saved['step'], 'caption_effect': effects,
               'single_attribute_edit_metrics': edit_metrics,
               'semantic_accuracy_measured': False, 'quality_gate_applied': False, 'rows': rows}
    torch.save(samples, artifact/'pilot-samples.pt')
    (artifact/'pilot-metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    compare_pilot(artifact, datasets, torch.load(control_dir/'pilot-samples.pt', weights_only=True, map_location='cpu'), samples)
    compare_edits(artifact, selection, torch.load(edit_dir/'samples.pt', weights_only=True, map_location='cpu'), edits, datasets)
    print(json.dumps({key:value for key,value in metrics.items() if key!='rows'}, indent=2))


if __name__ == '__main__':
    main()
