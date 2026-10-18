"""Evaluate one independent text-attention block in the 16x16 decoder."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from avatar_diffusion import evaluate_quality, sample_conditional, train as trainer
from avatar_diffusion.ddpm import DDPM, timestep_embedding
from avatar_diffusion.reference_model import ReferenceConditionalUNet as ConditionalUNet
from experiments import caption_order_training, compare_selection

PROTOCOL = Path('experiments/results/decoder-attention-protocol.json')
ARCHITECTURE = 'independent_decoder_cross_attention_16x16_plus_bottleneck_8x8'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DecoderAttentionUNet(ConditionalUNet):
    """Read text after up16 with dedicated weights and an initially zero residual."""

    def __init__(self, vocabulary_size, max_length, base_channels=32):
        super().__init__(vocabulary_size, max_length, base_channels)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261010)
            self.decoder_query_norm = nn.LayerNorm(base_channels)
            self.decoder_cross_attention = nn.MultiheadAttention(
                base_channels, 4, kdim=64, vdim=64, batch_first=True)
            nn.init.zeros_(self.decoder_cross_attention.out_proj.weight)
            nn.init.zeros_(self.decoder_cross_attention.out_proj.bias)

    def condition_decoder(self, features, context):
        tokens, valid = context
        queries = features.flatten(2).transpose(1, 2)
        attended, _ = self.decoder_cross_attention(
            self.decoder_query_norm(queries), tokens, tokens,
            key_padding_mask=~valid, need_weights=False)
        return (queries + attended).transpose(1, 2).reshape_as(features)

    def forward(self, image, timesteps, context):
        if image.ndim != 4 or image.shape[1:] != (3, 32, 32):
            raise ValueError('Expected images with shape (batch, 3, 32, 32)')
        time = self.time(timestep_embedding(timesteps, self.input.out_channels))
        positioned = torch.cat((image, self.coordinates.expand(image.shape[0], -1, -1, -1)), dim=1)
        high = self.down32(self.input(positioned), time)
        low = self.down16(self.downsample(high), time)
        middle = self.condition(self.middle(self.downsample(low), time), context)
        low = self.up16(torch.cat((F.interpolate(middle, scale_factor=2, mode='nearest'), low), dim=1), time)
        low = self.condition_decoder(low, context)
        high = self.up32(torch.cat((F.interpolate(low, scale_factor=2, mode='nearest'), high), dim=1), time)
        return self.output(high)


def expand_snapshot(saved):
    """Transfer all trained weights/moments; only new attention parameters start fresh."""
    if saved['format_version'] != 3 or len(saved['optimizer']['param_groups']) != 1:
        raise ValueError('Expected the standard format-3 single-group AdamW checkpoint')
    config = saved['config']
    text = config['text']
    base = DDPM(ConditionalUNet(len(text['tokens']), text['max_length'], config['base_channels']), config['timesteps'])
    model = DDPM(DecoderAttentionUNet(len(text['tokens']), text['max_length'], config['base_channels']), config['timesteps'])
    names = [name for name, _ in model.named_parameters()]
    old_names = [name for name, _ in base.named_parameters()]
    old_ids = saved['optimizer']['param_groups'][0]['params']
    if names[:len(old_names)] != old_names or old_ids != list(range(len(old_names))):
        raise ValueError('Optimizer parameter order differs from the standard architecture')
    base.load_state_dict(saved['model'])
    state = model.state_dict()
    if not saved['model'].keys() < state.keys():
        raise ValueError('Expected only the dedicated decoder parameters to be added')
    for name in state.keys() - saved['model'].keys():
        if not name.startswith('denoiser.decoder_'):
            raise ValueError('Unexpected new parameter outside decoder attention')
    state.update(saved['model'])
    model.load_state_dict(state)
    expanded = deepcopy(saved)
    expanded['model'] = model.state_dict()
    expanded['optimizer']['param_groups'][0]['params'] = list(range(len(names)))
    return expanded


def protocol():
    """Bind training and evaluation to sources frozen before the pilot."""
    result = json.loads(PROTOCOL.read_text())
    for name, expected in result['source_sha256'].items():
        if digest(name) != expected:
            raise ValueError(f'Frozen source changed: {name}')
    return result


def train(arguments):
    declared = protocol()
    args = trainer.build_parser().parse_args(arguments)
    if (not args.conditional or not args.resume or args.steps != declared['final_step']
            or digest(args.resume) != declared['initial_checkpoint_sha256']):
        raise ValueError('Use the frozen conditional 16k source and 18k final update count')
    if args.output.exists():
        raise ValueError('Use a new output directory')
    saved = torch.load(args.resume, map_location='cpu', weights_only=True)
    expanded = expand_snapshot(saved)
    args.output.mkdir(parents=True)
    start = args.output/'start.pt'
    torch.save(expanded, start)
    (args.output/'experiment.json').write_text(json.dumps({
        **declared, 'architecture': ARCHITECTURE, 'arguments': arguments,
        'prepared_start_sha256': digest(start)}, indent=2)+'\n')
    args.resume = start
    with patch.object(trainer, 'ConditionalUNet', DecoderAttentionUNet):
        return trainer.train(args)


def evaluate(action, arguments):
    declared = protocol()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=Path('data/prepared/manifest.json'))
    parser.add_argument('--data-root', type=Path, default=Path('data/raw/cartoonset10k'))
    if action == 'conditioning':
        parser.add_argument('--control', type=Path, required=True)
        parser.add_argument('--probe', type=Path, required=True)
    elif action == 'quality':
        parser.add_argument('--inception-weights', type=Path, required=True)
    else:
        parser.add_argument('--evaluation', type=Path, required=True)
    args = parser.parse_args(arguments)
    experiment = json.loads((args.checkpoint.parent/'experiment.json').read_text())
    if (experiment['source_sha256'] != declared['source_sha256']
            or experiment['architecture'] != ARCHITECTURE):
        raise ValueError('Checkpoint architecture or source differs from the declared experiment')
    if args.output.exists():
        raise ValueError('Use a new evaluation directory')
    with patch.object(sample_conditional, 'ReferenceConditionalUNet', DecoderAttentionUNet):
        if action == 'conditioning':
            if digest(args.control) != declared['edit_reference_sha256'] or digest(args.probe) != declared['probe_sha256']:
                raise ValueError('Use the frozen edit reference and probe')
            compare_selection.evaluate(args)
        elif action == 'quality':
            evaluate_quality.evaluate(args.checkpoint, args.inception_weights, args.manifest, args.data_root, args.output)
        else:
            caption_order_training.robustness(args.checkpoint, args.evaluation, args.output)


def decide(semantic, quality, order):
    """Require semantic gain, quality non-regression and order-stability non-regression."""
    for key in ('control_checkpoint_sha256', 'candidate_checkpoint_sha256'):
        if semantic[key] != quality[key] or semantic[key] != order[key]:
            raise ValueError('Decision inputs refer to different checkpoints')
    checks = {'semantic_gate': semantic['pilot_passed'],
              'quality_preserved': quality['paired_95_interval'][1] <= .01,
              'order_stability_preserved': order['ratio'] <= 1.10 and order['paired_95_interval'][1] <= .01}
    return {'checks': checks, 'pilot_passed': all(checks.values()),
            'control_checkpoint_sha256': semantic['control_checkpoint_sha256'],
            'candidate_checkpoint_sha256': semantic['candidate_checkpoint_sha256'],
            'promotion': False,
            'promotion_requirement': 'A passing pilot still requires the separate existing demo criteria',
            'limitation': 'One matched 2k continuation from trained weights; not a from-scratch architecture comparison'}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('train', 'conditioning', 'quality', 'robustness'):
        raise SystemExit('Use train, conditioning, quality or robustness')
    action, arguments = sys.argv[1], sys.argv[2:]
    train(arguments) if action == 'train' else evaluate(action, arguments)


if __name__ == '__main__':
    main()
