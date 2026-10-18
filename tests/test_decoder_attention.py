"""Decoder attention must preserve the starting model and isolate the new pathway."""

import unittest

import torch

from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.reference_model import ReferenceConditionalUNet as ConditionalUNet
from experiments.decoder_attention import DecoderAttentionUNet, decide, expand_snapshot


class DecoderAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_initial_predictions_and_rng_match_baseline_and_decoder_is_16x16(self):
        torch.manual_seed(42)
        base = ConditionalUNet(12, 8, 8).eval()
        baseline_rng = torch.get_rng_state()
        torch.manual_seed(42)
        candidate = DecoderAttentionUNet(12, 8, 8).eval()
        self.assertTrue(torch.equal(baseline_rng, torch.get_rng_state()))
        for name, tensor in base.state_dict().items():
            self.assertTrue(torch.equal(tensor, candidate.state_dict()[name]))
        shapes = []
        hook = candidate.decoder_query_norm.register_forward_pre_hook(lambda module, args: shapes.append(args[0].shape))
        image, steps = torch.randn(2, 3, 32, 32), torch.tensor([10, 80])
        ids, valid = torch.tensor([[2, 5, 3, 0], [2, 6, 7, 3]]), torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
        with torch.no_grad():
            self.assertTrue(torch.equal(base(image, steps, base.encode_text(ids, valid)),
                                        candidate(image, steps, candidate.encode_text(ids, valid))))
        hook.remove()
        self.assertEqual(shapes, [torch.Size([2, 256, 8])])
        self.assertIsNot(candidate.cross_attention, candidate.decoder_cross_attention)

    def test_new_attention_receives_gradients_after_zero_projection_opens(self):
        model = DecoderAttentionUNet(12, 8, 8)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        image, steps = torch.randn(2, 3, 32, 32), torch.tensor([10, 70])
        ids, valid = torch.tensor([[2, 5, 3], [2, 7, 3]]), torch.ones(2, 3, dtype=torch.bool)
        for update in range(2):
            optimizer.zero_grad(set_to_none=True)
            model(image, steps, model.encode_text(ids, valid)).square().mean().backward()
            attention = model.decoder_cross_attention
            self.assertGreater(float(attention.out_proj.weight.grad.abs().sum()), 0)
            if update == 1:
                self.assertGreater(float(attention.q_proj_weight.grad.abs().sum()), 0)
                self.assertGreater(float(attention.k_proj_weight.grad.abs().sum()), 0)
                self.assertGreater(float(attention.v_proj_weight.grad.abs().sum()), 0)
                self.assertGreater(float(model.text_encoder.tokens.weight.grad.abs().sum()), 0)
            optimizer.step()

    def test_learned_decoder_attention_ignores_masked_tokens(self):
        model = DecoderAttentionUNet(12, 8, 8).eval()
        torch.nn.init.normal_(model.decoder_cross_attention.out_proj.weight)
        features = torch.randn(2, 8, 16, 16)
        tokens, valid = torch.randn(2, 4, 64), torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
        changed = tokens.clone()
        changed[~valid] += 1000
        with torch.no_grad():
            self.assertTrue(torch.equal(model.condition_decoder(features, (tokens, valid)),
                                        model.condition_decoder(features, (changed, valid))))

    def test_snapshot_preserves_weights_moments_rng_and_old_optimizer_steps(self):
        base = DDPM(ConditionalUNet(12, 8, 8), 100)
        optimizer = torch.optim.AdamW(base.parameters(), lr=.0002)
        sum(p.square().mean() for p in base.parameters()).backward()
        optimizer.step()
        saved = {'format_version': 3, 'model': base.state_dict(), 'optimizer': optimizer.state_dict(),
                 'config': {'text': {'tokens': list(range(12)), 'max_length': 8}, 'base_channels': 8, 'timesteps': 100},
                 'rng': {'torch_cpu': torch.get_rng_state()}, 'sampler': {'epoch': 1, 'next_batch': 0}}
        expanded = expand_snapshot(saved)
        candidate = DDPM(DecoderAttentionUNet(12, 8, 8), 100)
        candidate.load_state_dict(expanded['model'])
        resumed = torch.optim.AdamW(candidate.parameters(), lr=.0002)
        resumed.load_state_dict(expanded['optimizer'])
        for name, tensor in saved['model'].items():
            self.assertTrue(torch.equal(tensor, candidate.state_dict()[name]))
        for key, values in saved['optimizer']['state'].items():
            for field, tensor in values.items():
                self.assertTrue(torch.equal(tensor, expanded['optimizer']['state'][key][field]))
        self.assertTrue(torch.equal(saved['rng']['torch_cpu'], expanded['rng']['torch_cpu']))
        self.assertEqual(saved['sampler'], expanded['sampler'])
        self.assertGreater(len(expanded['optimizer']['param_groups'][0]['params']), len(saved['optimizer']['state']))
        sum(p.square().mean() for p in candidate.parameters()).backward()
        resumed.step()
        for name, p in candidate.named_parameters():
            self.assertEqual(int(resumed.state[p]['step']), 1 if name.startswith('denoiser.decoder_') else 2)

    def test_decision_rejects_each_regression_and_unpaired_reports(self):
        bound = {'control_checkpoint_sha256': 'a', 'candidate_checkpoint_sha256': 'b'}
        semantic = {**bound, 'pilot_passed': True}
        quality = {**bound, 'paired_95_interval': [-.01, .005]}
        order = {**bound, 'ratio': 1., 'paired_95_interval': [-.01, .005]}
        self.assertTrue(decide(semantic, quality, order)['pilot_passed'])
        self.assertFalse(decide({**semantic, 'pilot_passed': False}, quality, order)['pilot_passed'])
        self.assertFalse(decide(semantic, {**quality, 'paired_95_interval': [0, .02]}, order)['pilot_passed'])
        self.assertFalse(decide(semantic, quality, {**order, 'ratio': 1.2})['pilot_passed'])
        self.assertFalse(decide(semantic, quality, {**order, 'paired_95_interval': [0, .02]})['pilot_passed'])
        with self.assertRaises(ValueError):
            decide(semantic, {**quality, 'candidate_checkpoint_sha256': 'c'}, order)
