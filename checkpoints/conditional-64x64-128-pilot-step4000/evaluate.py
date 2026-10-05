"""Evaluate the fixed continuation and preserve every original prompt/seed pair."""

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.evaluate_conditioning import validation_caption_effect
from avatar_diffusion.sample_conditional import load_model, sample_prompt


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    artifact = Path(__file__).resolve().parent
    protocol = json.loads((artifact / "protocol.json").read_text())
    model, vocabulary, saved = load_model(artifact / "checkpoint.pt")
    if saved["step"] != protocol["updates"] or saved["config"]["manifest_sha256"] != hashlib.sha256((artifact / "manifest.json").read_bytes()).hexdigest():
        raise ValueError("Use the declared final checkpoint and manifest")
    initial_dir = artifact.parent / "conditional-64x64-128-pilot-step2000"
    for name, key in (("checkpoint.pt", "initial_checkpoint_sha256"),
                      ("pilot-metrics.json", "initial_metrics_sha256")):
        if hashlib.sha256((initial_dir / name).read_bytes()).hexdigest() != protocol[key]:
            raise ValueError("Declared starting artifact changed")
    initial = torch.load(initial_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    start = protocol["start_step"]
    if (initial["step"] != start or saved["config"] != initial["config"]
            or saved["training_images"] != initial["training_images"]
            or saved["validation_images"] != initial["validation_images"]
            or saved["loss_history"][:start] != initial["loss_history"]
            or saved["batch_sizes"][:start] != initial["batch_sizes"]):
        raise ValueError("Continuation must retain configuration, source IDs and initial history")
    generator = torch.Generator().set_state(initial["rng"]["training_generator"])
    for count in saved["batch_sizes"][start:]:
        torch.randint(saved["config"]["timesteps"], (count,), generator=generator)
        torch.randn((count, 3, 64, 64), generator=generator)
    if not torch.equal(generator.get_state(), saved["rng"]["training_generator"]):
        raise ValueError("Continuation noise consumption differs")
    datasets = {split: AvatarDataset(artifact / "manifest.json", Path("data/raw/cartoonset10k"), split,
                                     vocabulary=vocabulary) for split in ("train", "validation")}
    if len(datasets['train']) != 128 or len(datasets['validation']) != 32:
        raise ValueError("Expected the declared larger subset")
    effects = {split: validation_caption_effect(model, data, protocol['caption_effect_seed']) for split, data in datasets.items()}
    control_effects = {}
    for step in (8000, 12000):
        path = artifact.parent / f"conditional-64x64-width64-step{step}/checkpoint.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol['control_checkpoints'][str(step)]:
            raise ValueError("Control checkpoint changed")
        control, control_vocab, _ = load_model(path)
        if control_vocab != vocabulary:
            raise ValueError("Controls must use identical vocabulary")
        control_effects[str(step)] = validation_caption_effect(control, datasets['validation'], protocol['caption_effect_seed'])
    rows, samples = [], []
    for split, data in datasets.items():
        for index in range(protocol['evaluation_prompts_per_split']):
            pair = [sample_prompt(model, vocabulary, data.captions[index], seed) for seed in protocol['evaluation_seeds']]
            samples.extend(pair)
            rows.append({'split':split, 'image':data.names[index], 'prompt':data.captions[index], 'seeds':protocol['evaluation_seeds'],
                         'seed_change_pixel_rmse':((pair[0]-pair[1]).square().mean()/4).sqrt().item()})
        for start in (0, 4):
            sheet = Image.new('RGB',(3*96,4*120),'white'); draw=ImageDraw.Draw(sheet)
            offset = 0 if split == 'train' else protocol['evaluation_prompts_per_split'] * 2
            for row,index in enumerate(range(start,start+4)):
                cells=[data[index][0], *samples[offset+index*2:offset+index*2+2]]
                for col,image in enumerate(cells):
                    pixels=((image.clamp(-1,1)+1)*127.5).round().byte().permute(1,2,0).numpy()
                    sheet.paste(Image.fromarray(pixels).resize((96,96),Image.Resampling.NEAREST),(col*96,row*120))
                    draw.text((col*96,row*120+98),f'{split} {index}' if col==0 else f'seed {col-1}',fill='black')
            sheet.save(artifact/f'{split}-samples-{start:02d}-{start+3:02d}.png')
    reference = json.loads((initial_dir / "pilot-metrics.json").read_text())
    for current, previous in zip(rows, reference["rows"]):
        if any(current[key] != previous[key] for key in ("split", "image", "prompt", "seeds")):
            raise ValueError("Compare identical fixed prompts and seeds")
    if len(rows) != len(reference["rows"]):
        raise ValueError("Preserve the full fixed sample set")
    tensor=torch.stack(samples)
    if tensor.shape != (32,3,64,64) or not torch.isfinite(tensor).all():
        raise ValueError('Expected every declared finite sample')
    torch.save(tensor,artifact/'pilot-samples.pt')
    metrics={'checkpoint_sha256':hashlib.sha256((artifact/'checkpoint.pt').read_bytes()).hexdigest(),
             'checkpoint_step':saved['step'], 'caption_effect':effects, 'four_target_controls_on_same_32_validation':control_effects,
             'sample_selection':'first eight sorted training IDs and first eight sorted validation IDs, fixed before evaluation',
             'attribute_accuracy_measured':False, 'quality_gate_applied':False,
             'prompt_sensitivity':{
                 'purpose':'repeat the previous pixel diagnostic on the unchanged prompt set; pixel distances are not semantic accuracy',
                 'same_seed_across_all_16_prompts_mean_pixel_rmse':[
                     (torch.pdist(tensor[seed::2].flatten(1)) / (2 * (3*64*64)**0.5)).mean().item()
                     for seed in range(2)],
                 'same_prompt_seed_change_mean_pixel_rmse':sum(row['seed_change_pixel_rmse'] for row in rows)/len(rows)},
             'rows':rows}
    (artifact/'pilot-metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps({k:v for k,v in metrics.items() if k!='rows'},indent=2))


if __name__ == '__main__':
    main()
