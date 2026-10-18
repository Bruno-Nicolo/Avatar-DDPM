"""Check null-text training, exact guidance algebra and standard reverse sampling."""

import json
from pathlib import Path
import tempfile
import unittest

import torch

from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.conditional_unet import ConditionalUNet
from experiments.cfg_ablation import GuidedDDPM, drop_text_batch, null_tokens, source_hash, training_protocol


class ContextDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, image, timesteps, context):
        self.calls.append((image.clone(), timesteps.clone()))
        return torch.ones_like(image) * context[0][:, 0, 0, None, None, None]


class CFGTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        caption = caption_from_attributes({field: 0 for field in ATTRIBUTE_VARIANTS})
        self.vocabulary = Vocabulary.from_training_captions([caption])
        self.ids, self.valid = (torch.from_numpy(value)[None] for value in self.vocabulary.encode(caption))

    def test_null_is_valid_and_dropout_leaves_noise_rng_unchanged(self):
        ids, valid = null_tokens(self.vocabulary, 128)
        self.assertTrue(valid[:, :2].all())
        self.assertFalse(valid[:, 2:].any())
        self.assertTrue((ids[:, 2:] == 0).all())
        batch = (torch.zeros(128, 3, 32, 32), self.ids.repeat(128, 1), self.valid.repeat(128, 1))
        state = torch.get_rng_state().clone()
        first = drop_text_batch(batch, self.vocabulary, 42, 17)
        restored = drop_text_batch(batch, self.vocabulary, 42, 17)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, restored)))
        dropped = first[2].sum(1) == 2
        self.assertTrue(dropped.any() and (~dropped).any())
        self.assertTrue(torch.equal(first[1][dropped], ids[dropped]))
        self.assertTrue(torch.equal(first[1][~dropped], batch[1][~dropped]))

    def test_null_text_receives_gradients(self):
        model = DDPM(ConditionalUNet(len(self.vocabulary.tokens), 82, 8), 25)
        context = model.denoiser.encode_text(*null_tokens(self.vocabulary, 2))
        clean, noise = torch.randn(2, 3, 32, 32), torch.randn(2, 3, 32, 32)
        loss = model.loss(clean, torch.tensor([0, 24]), noise, context)
        loss.backward()
        gradient = model.denoiser.text_encoder.tokens.weight.grad
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient[self.vocabulary.token_to_id["<bos>"]].abs().sum(), 0)

    def test_guidance_combines_same_latent_and_time_predictions(self):
        denoiser = ContextDenoiser()
        model = GuidedDDPM(denoiser, 25, 3)
        model.null_context = (torch.tensor([[[2.]]]), torch.ones(1, 1, dtype=torch.bool))
        context = (torch.full((2, 1, 1), 5.), torch.ones(2, 1, dtype=torch.bool))
        image, timesteps = torch.randn(2, 3, 32, 32), torch.tensor([0, 24])
        self.assertTrue(torch.equal(model.predict(image, timesteps, context), torch.full_like(image, 11.)))
        self.assertEqual(len(denoiser.calls), 2)
        for received_image, received_steps in denoiser.calls:
            self.assertTrue(torch.equal(received_image, image))
            self.assertTrue(torch.equal(received_steps, timesteps))

    def test_scale_one_is_bitwise_standard_sampling_with_same_parameters(self):
        denoiser = ConditionalUNet(len(self.vocabulary.tokens), 82, 8).eval()
        base, guided = DDPM(denoiser, 25).eval(), GuidedDDPM(denoiser, 25, 1).eval()
        context = denoiser.encode_text(self.ids, self.valid)
        with torch.no_grad():
            a = base.sample(1, torch.device("cpu"), torch.Generator().manual_seed(17), context)
            b = guided.sample(1, torch.device("cpu"), torch.Generator().manual_seed(17), context)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(sum(p.numel() for p in base.parameters()), sum(p.numel() for p in guided.parameters()))

    def test_invalid_guidance_and_missing_null_context_rejected(self):
        for guidance in (-1, 0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                GuidedDDPM(ContextDenoiser(), 25, guidance)
        model = GuidedDDPM(ContextDenoiser(), 25, 2)
        with self.assertRaisesRegex(ValueError, "null context"):
            model.predict(torch.zeros(1, 3, 32, 32), torch.tensor([0]), (torch.ones(1, 1, 1), None))

    def test_provenance_rejects_weights_without_matching_null_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = {"action": "train", "source_sha256": source_hash(),
                        "null_probability": .1, "null_text": "BOS EOS"}
            for key, value in (("action", "evaluate"), ("source_sha256", "wrong"),
                               ("null_probability", 0.), ("null_text", "empty mask")):
                (root / "experiment.json").write_text(json.dumps({**protocol, key: value}))
                with self.assertRaisesRegex(ValueError, "CFG training"):
                    training_protocol(root / "checkpoint.pt")
