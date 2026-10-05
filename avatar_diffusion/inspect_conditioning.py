"""Measure the learned text-to-attention-to-noise path with fixed inputs and no updates."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from avatar_diffusion.data import load_normalized_image
from avatar_diffusion.sample_conditional import load_model


def rms(tensor):
    """Root mean square over every tensor element, without changing its scale."""
    return tensor.square().mean().sqrt().item()


@torch.no_grad()
def trace_prediction(model, image, times, context, remove_attention=False):
    """Observe real module outputs; optionally zero the attention residual for one call."""
    captured = {}

    def middle_hook(module, inputs, output):
        captured['features'] = output.detach().clone()

    def attention_hook(module, inputs, output):
        captured['attention'] = output[0].detach().clone()
        if remove_attention:
            return torch.zeros_like(output[0]), output[1]

    handles = [model.denoiser.middle.register_forward_hook(middle_hook),
               model.denoiser.cross_attention.register_forward_hook(attention_hook)]
    try:
        prediction = model.predict(image, times, context)
    finally:
        for handle in handles:
            handle.remove()
    return prediction, captured


def encode_contexts(model, vocabulary, cases):
    """Encode the frozen original/color/shape captions, retaining validity masks."""
    contexts = {}
    for kind in ('original', 'color', 'shape'):
        encoded = [vocabulary.encode(case['prompts'][kind]) for case in cases]
        if any(1 in pair[0] for pair in encoded):
            raise ValueError('Inspection requires captions without unknown tokens')
        ids, valid = (torch.stack([torch.from_numpy(pair[field]) for pair in encoded]) for field in (0, 1))
        contexts[kind] = model.denoiser.encode_text(ids, valid)
    return contexts


def embedding_metrics(contexts):
    """Compare masked mean token features; different token positions are not aligned."""
    pooled = {kind: (tokens * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
              for kind, (tokens, valid) in contexts.items()}
    original = pooled['original']
    return {kind: {'pooled_embedding_delta_rms': rms(pooled[kind] - original),
                   'pooled_embedding_original_rms': rms(original),
                   'pooled_embedding_delta_relative_rms': rms(pooled[kind] - original) / rms(original),
                   'per_prompt_cosine_similarity': torch.nn.functional.cosine_similarity(original, pooled[kind]).tolist()}
            for kind in ('color', 'shape')}


@torch.no_grad()
def inspect_input(model, image, times, contexts, noise):
    """Propagate the same image/time tensor through each edited context and an ablation."""
    baseline, original = trace_prediction(model, image, times, contexts['original'])
    if not torch.equal(baseline, model.predict(image, times, contexts['original'])):
        raise ValueError('Observational hooks changed the prediction')
    alpha = model.cumulative_alphas[times, None, None, None]
    baseline_x0 = (image - (1-alpha).sqrt()*baseline) / alpha.sqrt()
    feature_rms, attention_rms = rms(original['features']), rms(original['attention'])
    result = {'feature_rms': feature_rms, 'attention_residual_rms': attention_rms,
              'attention_to_feature_rms_ratio': attention_rms / feature_rms,
              'original_prediction_rms': rms(baseline), 'original_noise_mse': (baseline-noise).square().mean().item(),
              'edits': {}}
    for kind in ('color', 'shape'):
        prediction, trace = trace_prediction(model, image, times, contexts[kind])
        if not torch.equal(trace['features'], original['features']):
            raise ValueError('Baseline architecture must keep pre-attention features independent of text')
        edited_x0 = (image - (1-alpha).sqrt()*prediction) / alpha.sqrt()
        result['edits'][kind] = {'unclipped_x0_delta_rms': rms(edited_x0-baseline_x0),
                                'clipped_x0_delta_rms': rms(edited_x0.clamp(-1,1)-baseline_x0.clamp(-1,1)),
                                'attention_delta_rms': rms(trace['attention'] - original['attention']),
                                'attention_delta_relative_rms': rms(trace['attention'] - original['attention']) / attention_rms,
                                'prediction_delta_rms': rms(prediction-baseline),
                                'prediction_delta_relative_rms': rms(prediction-baseline) / rms(baseline),
                                'edited_noise_mse': (prediction-noise).square().mean().item(),
                                'per_prompt_prediction_delta_rms': (prediction-baseline).square().mean((1,2,3)).sqrt().tolist()}
    ablated, _ = trace_prediction(model, image, times, contexts['original'], remove_attention=True)
    result['attention_ablation'] = {'prediction_delta_rms': rms(ablated-baseline),
                                   'noise_mse': (ablated-noise).square().mean().item(),
                                   'noise_mse_ratio': (ablated-noise).square().mean().item() / result['original_noise_mse']}
    if not torch.equal(baseline, model.predict(image, times, contexts['original'])):
        raise ValueError('Ablation hooks were not removed')
    return result


def gradient_metrics(model, vocabulary, cases, image, times, noise):
    """Measure local loss gradients in eval mode without backward accumulation or an optimizer."""
    context = encode_contexts(model, vocabulary, cases)['original']
    parameters = {'token_embeddings': model.denoiser.text_encoder.tokens.weight,
                  'text_first_layer': model.denoiser.text_encoder.layers[0].linear1.weight,
                  'attention_key_projection': model.denoiser.cross_attention.k_proj_weight,
                  'attention_value_projection': model.denoiser.cross_attention.v_proj_weight,
                  'attention_output_projection': model.denoiser.cross_attention.out_proj.weight,
                  'image_input_convolution': model.denoiser.input.weight}
    loss = (model.predict(image, times, context) - noise).square().mean()
    gradients = torch.autograd.grad(loss, [context[0], *parameters.values()])
    return {'loss': loss.item(), 'encoded_context_gradient_rms': rms(gradients[0]),
            'parameter_gradient_rms': {name: rms(gradient) for name, gradient in zip(parameters, gradients[1:])},
            'parameter_grad_buffers_empty': all(parameter.grad is None for parameter in model.parameters())}


def inspect(checkpoint, selection_path, data_root, output):
    """Inspect the baseline quarter-resolution attention model on the frozen eight cases."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    selection = json.loads(selection_path.read_text())
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != selection['checkpoint_sha256']:
        raise ValueError('Frozen edit selection and checkpoint differ')
    model, vocabulary, saved = load_model(checkpoint)
    if saved['config']['text']['conditioning'] != f"cross_attention_{model.denoiser.image_size//4}x{model.denoiser.image_size//4}":
        raise ValueError('This probe isolates the baseline single-attention architecture')
    cases = selection['cases']
    if (selection['split'] != 'validation' or len(cases) != 8
            or len({case['image'] for case in cases}) != 8
            or not {case['image'] for case in cases} <= set(saved['validation_images'])):
        raise ValueError('Require eight distinct checkpoint-validation cases')
    clean = torch.stack([torch.from_numpy(load_normalized_image(data_root / case['image'], model.denoiser.image_size)) for case in cases])
    for case in cases:
        name = case['image']
        for path, key in ((data_root/name, 'image_sha256'), ((data_root/name).with_suffix('.csv'), 'metadata_sha256')):
            if hashlib.sha256(path.read_bytes()).hexdigest() != selection['sources'][name][key]:
                raise ValueError('Frozen validation source changed')
    with torch.no_grad():
        contexts = encode_contexts(model, vocabulary, cases)
        embeddings = embedding_metrics(contexts)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(10042))
    rows, gradients = [], []
    for step in (10, 30, 50, 70, 90, 99):
        times = torch.full((len(cases),), step, dtype=torch.long)
        image = model.noisy_image(clean, times, noise)
        rows.append({'input': 'teacher_forced', 'timestep': step,
                     'cumulative_alpha': model.cumulative_alphas[step].item(),
                     **inspect_input(model, image, times, contexts, noise)})
        if step in (10, 50, 90, 99):
            gradients.append({'timestep': step, **gradient_metrics(model, vocabulary, cases, image, times, noise)})
    initial = torch.randn((1, *clean.shape[1:]), generator=torch.Generator().manual_seed(0)).expand_as(clean).clone()
    times = torch.full((len(cases),), len(model.betas)-1, dtype=torch.long)
    # Initial Gaussian noise is the sampler input, not a corruption with a known real-image noise target.
    start = inspect_input(model, initial, times, contexts, initial)
    for key in ('original_noise_mse',):
        start.pop(key)
    for row in start['edits'].values():
        row.pop('edited_noise_mse')
    for key in ('noise_mse', 'noise_mse_ratio'):
        start['attention_ablation'].pop(key)
    result = {'checkpoint_sha256': checkpoint_hash,
              'selection_sha256': hashlib.sha256(selection_path.read_bytes()).hexdigest(),
              'checkpoint_step': saved['step'], 'images': [case['image'] for case in cases],
              'embedding_summary': embeddings, 'teacher_forced': rows,
              'sampler_start_seed0': start, 'local_gradients': gradients,
              'training_updates_added': 0, 'semantic_accuracy_measured': False}
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
        raise ValueError('Inspection modified the checkpoint')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'embeddings': embeddings, 'teacher_forced': rows, 'sampler_start': start, 'gradients': gradients}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('data/raw/cartoonset10k'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inspect(args.checkpoint, args.selection, args.data_root, args.output)


if __name__ == '__main__':
    main()
