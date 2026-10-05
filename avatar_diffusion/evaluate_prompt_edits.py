"""Inspect single-attribute edits on fixed validation prompts without an attribute judge."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.attribute_labels import ATTRIBUTE_LABELS
from avatar_diffusion.captions import CAPTION_STYLES, caption_from_attributes
from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.evaluate_conditioning import alternate
from avatar_diffusion.evaluate_shape_visual import _image, save_references
from avatar_diffusion.sample_conditional import load_model, sample_prompt


def select_edits(manifest, data_root, validation_names, fields):
    """Use the first eight validation IDs and edit one field into a training-seen pair."""
    if len(validation_names) < 8 or (fields is not None and not {'face_color', 'face_shape'} <= set(fields)):
        raise ValueError('Require eight validation images and both face attributes in captions')
    train = sorted(row['image'] for row in manifest['records'] if row['split'] == 'train')
    attributes = {name: read_attributes((data_root / name).with_suffix('.csv')) for name in train}
    pairs = {(attrs['face_color'], attrs['face_shape']) for attrs in attributes.values()}
    cases = []
    for index, name in enumerate(validation_names[:8]):
        original = read_attributes((data_root / name).with_suffix('.csv'))
        color = alternate(original['face_color'], 11, original['face_shape'], pairs, 'face_color', 'distant')
        shape = next((original['face_shape'] + offset) % 7 for offset in (3, 4, 5, 6, 1, 2)
                     if (original['face_color'], (original['face_shape'] + offset) % 7) in pairs)
        variants = {'original': original, 'color': dict(original, face_color=color),
                    'shape': dict(original, face_shape=shape)}
        prompts = {kind: caption_from_attributes(attrs, fields) for kind, attrs in variants.items()}
        for kind, field in (('color', 'face_color'), ('shape', 'face_shape')):
            if {key for key in original if original[key] != variants[kind][key]} != {field}:
                raise ValueError('Each edit must change exactly one metadata field')
            if prompts[kind] == prompts['original']:
                raise ValueError('The changed attribute must be visible in the caption')
        cases.append({'id': f'p{index}', 'image': name, 'attributes': variants, 'prompts': prompts})
    references = {str(shape): [name for name in train if attributes[name]['face_shape'] == shape][:3]
                  for shape in range(7)}
    colors = {str(color): next(name for name in train if attributes[name]['face_color'] == color)
              for color in range(11)}
    if any(len(names) != 3 for names in references.values()):
        raise ValueError('Require three training references per shape')
    return cases, references, colors


@torch.no_grad()
def noise_effect(model, vocabulary, cases, targets):
    """Reuse one noise tensor at five levels for original, color-edited and shape-edited text."""
    contexts = {}
    for kind in ('original', 'color', 'shape'):
        encoded = [vocabulary.encode(row['prompts'][kind]) for row in cases]
        ids, valid = (torch.stack([torch.from_numpy(pair[field]) for pair in encoded]) for field in (0, 1))
        contexts[kind] = model.denoiser.encode_text(ids, valid)
    noise = torch.randn(targets.shape, generator=torch.Generator().manual_seed(10042))
    rows = []
    for step in (10, 30, 50, 70, 90):
        times = torch.full((len(targets),), step, dtype=torch.long)
        noisy = model.noisy_image(targets, times, noise)
        rows.append({'timestep': step, **{kind: (model.predict(noisy, times, context) - noise).square().mean().item()
                                          for kind, context in contexts.items()}})
    means = {kind: sum(row[kind] for row in rows) / len(rows) for kind in contexts}
    return {'noise_seed': 10042, 'noise_protocol': 'one tensor reused across timesteps and caption variants',
            'rows': rows, 'mean_noise_mse': means,
            'color_to_original_mse_ratio': means['color'] / means['original'],
            'shape_to_original_mse_ratio': means['shape'] / means['original']}


def save_pairs(cases, targets, samples, output):
    """Show every source/original/color/shape triplet in consecutive groups of four."""
    for seed in (0, 1):
        for start in (0, 4):
            sheet = Image.new('RGB', (416, 40 + 4 * 132), 'white')
            draw = ImageDraw.Draw(sheet)
            for col, title in enumerate(('source', 'original', 'color edit', 'shape edit')):
                draw.text((col * 104 + 4, 8), title, fill='black')
            for row, index in enumerate(range(start, start + 4)):
                case = cases[index]
                original = case['attributes']['original']
                top = 40 + row * 132
                draw.text((4, top), f"{case['id']} seed {seed}: color {original['face_color']} -> {case['attributes']['color']['face_color']}; shape {original['face_shape']} -> {case['attributes']['shape']['face_shape']}", fill='black')
                cells = [targets[index], *samples[index, seed]]
                for col, image in enumerate(cells):
                    sheet.paste(_image(image), (col * 104 + 4, top + 24))
            sheet.save(output / f'pairs-seed{seed}-{start:02d}-{start+3:02d}.png')


@torch.no_grad()
def evaluate(checkpoint, manifest_path, data_root, output):
    """Freeze selection before generating all eight validation prompts at seeds zero and one."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model, vocabulary, saved = load_model(checkpoint)
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if saved['config']['manifest_sha256'] != manifest_hash:
        raise ValueError('Checkpoint and validation manifest differ')
    dataset = AvatarDataset(manifest_path, data_root, 'validation')
    fields = CAPTION_STYLES[saved['config']['text'].get('caption_style', 'full')]
    cases, shapes, colors = select_edits(json.loads(manifest_path.read_text()), data_root, dataset.names, fields)
    reference_names = {name for names in shapes.values() for name in names} | set(colors.values())
    names = sorted(reference_names | {case['image'] for case in cases})
    selection = {'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                 'manifest_sha256': manifest_hash, 'checkpoint_step': saved['step'], 'image_size': dataset.image_size,
                 'split': 'validation', 'generation_seeds': [0, 1], 'sample_order': ['original', 'color', 'shape'],
                 'color_edit': 'largest absolute metadata-index difference among training-seen pairs',
                 'shape_edit': 'first training-seen cyclic offset in 3,4,5,6,1,2; not perceptual distance',
                 'cases': cases, 'shape_training_references': shapes, 'color_training_references': colors,
                 'sources': {name: {'image_sha256': hashlib.sha256((data_root / name).read_bytes()).hexdigest(),
                                    'metadata_sha256': hashlib.sha256((data_root / name).with_suffix('.csv').read_bytes()).hexdigest()}
                             for name in names}}
    output.mkdir(parents=True, exist_ok=True)
    selection_path = output / 'selection.json'
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError('Output contains a different fixed protocol or source selection')
    selection_path.write_text(json.dumps(selection, indent=2) + '\n')
    targets = torch.stack([torch.from_numpy(load_normalized_image(data_root / row['image'], dataset.image_size)) for row in cases])
    samples = torch.stack([torch.stack([torch.stack([sample_prompt(model, vocabulary, row['prompts'][kind], seed)
                                                   for kind in selection['sample_order']]) for seed in (0, 1)]) for row in cases])
    rows = []
    for index, case in enumerate(cases):
        seed_rmse = ((samples[index, 0, 0] - samples[index, 1, 0]).square().mean() / 4).sqrt().item()
        for seed in (0, 1):
            original, color, shape = samples[index, seed]
            rows.append({'id': case['id'], 'seed': seed,
                         'color_edit_pixel_rmse': ((original-color).square().mean()/4).sqrt().item(),
                         'shape_edit_pixel_rmse': ((original-shape).square().mean()/4).sqrt().item(),
                         'seed_change_pixel_rmse': seed_rmse})
    metrics = {'selection_sha256': hashlib.sha256(selection_path.read_bytes()).hexdigest(),
               'pairs_per_attribute': len(rows), 'generated_images': samples.numel() // (3 * dataset.image_size**2),
               'mean_pixel_rmse': {kind: sum(row[kind + '_pixel_rmse'] for row in rows)/len(rows)
                                   for kind in ('color_edit', 'shape_edit', 'seed_change')},
               'noise_effect_on_eight_validation_targets': noise_effect(model, vocabulary, cases, targets),
               'semantic_accuracy_measured': False, 'quality_gate_applied': False, 'rows': rows}
    torch.save(samples, output / 'samples.pt')
    save_pairs(cases, targets, samples, output)
    save_references(shapes, data_root, output / 'shape-references.png', dataset.image_size)
    sheet = Image.new('RGB', (264, 11*116), 'white'); draw = ImageDraw.Draw(sheet)
    for index in range(11):
        target = torch.from_numpy(load_normalized_image(data_root / colors[str(index)], dataset.image_size))
        sheet.paste(_image(target), (4, index*116)); draw.text((108,index*116+40), f'{index}: {ATTRIBUTE_LABELS["face_color"][index]}', fill='black')
    sheet.save(output / 'color-references.png')
    (output/'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(json.dumps({key:value for key,value in metrics.items() if key!='rows'}, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('data/raw/cartoonset10k'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.manifest, args.data_root, args.output)


if __name__ == '__main__':
    main()
