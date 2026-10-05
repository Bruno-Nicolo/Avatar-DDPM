"""Resolution contracts from source pixels through checkpoint inference."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from avatar_diffusion.attribute_probe import AttributeProbe
from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.data import load_normalized_image, preprocessing_for
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.evaluate_conditioning import verify_probe_manifest
from avatar_diffusion.sample_conditional import load_model, sample_prompt
from avatar_diffusion.text_encoder import (ConditionalUNet, DualResolutionConditionalUNet,
                                         MultiScaleConditionalUNet, conditioning_name)


class ResolutionTests(unittest.TestCase):
    def test_manifest_64_decodes_original_and_preserves_details(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.full((128, 128, 3), 255, dtype=np.uint8)
            pixels[::4, ::4] = 0
            Image.fromarray(pixels).save(root / "source.png")
            path = root / "manifest.json"
            path.write_text(json.dumps({"preprocessing": preprocessing_for(64),
                                        "records": [{"image": "source.png", "split": "train"}]}))
            dataset = AvatarDataset(path, root, "train")
            direct = dataset[0]
            self.assertEqual(direct.shape, (3, 64, 64))
            self.assertTrue(torch.equal(direct, torch.from_numpy(load_normalized_image(root / "source.png", 64))))
            upscaled = torch.nn.functional.interpolate(
                torch.from_numpy(load_normalized_image(root / "source.png", 32))[None],
                size=64, mode="nearest")[0]
            self.assertFalse(torch.equal(direct, upscaled))

    def test_64_models_train_sample_and_load_without_resolution_fallbacks(self):
        torch.set_num_threads(1)
        vocabulary = Vocabulary.from_training_captions(["a cartoon avatar"])
        ids, valid = (torch.from_numpy(value)[None] for value in vocabulary.encode("a cartoon avatar"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            for kind, architecture in (("attention", ConditionalUNet),
                                       ("attention-dual", DualResolutionConditionalUNet),
                                       ("multiscale-film", MultiScaleConditionalUNet)):
                with self.subTest(conditioning=kind):
                    model = DDPM(architecture(len(vocabulary.tokens), vocabulary.max_length, 8, 64), 25)
                    context = model.denoiser.encode_text(ids, valid)
                    loss = model.loss(torch.zeros(1, 3, 64, 64), torch.tensor([12]),
                                      torch.randn(1, 3, 64, 64), context)
                    loss.backward()
                    self.assertGreater(model.denoiser.text_encoder.tokens.weight.grad.abs().sum().item(), 0)
                    torch.save({"model": model.state_dict(), "config": {
                        "base_channels": 8, "image_size": 64, "timesteps": 25,
                        "text": {"tokens": vocabulary.tokens, "max_length": vocabulary.max_length,
                                 "conditioning": conditioning_name(kind, 64)}}}, path)
                    loaded, vocab, _ = load_model(path)
                    first = sample_prompt(loaded, vocab, "a cartoon avatar", 0)
                    self.assertEqual(first.shape, (3, 64, 64))
                    self.assertTrue(torch.equal(first, sample_prompt(loaded, vocab, "a cartoon avatar", 0)))
                    with self.assertRaisesRegex(ValueError, "Expected images"):
                        loaded.denoiser(torch.zeros(1, 3, 32, 32), torch.tensor([0]), context)
            unconditional = DDPM(UNet(8, 64), 25)
            self.assertEqual(unconditional.sample(1, torch.device("cpu")).shape, (1, 3, 64, 64))

    def test_probe_and_manifest_resolution_mismatch_is_rejected(self):
        probe = AttributeProbe(64)
        color, shape = probe(torch.zeros(2, 3, 64, 64))
        self.assertEqual(color.shape, (2, 11))
        self.assertEqual(shape.shape, (2, 7))
        with self.assertRaisesRegex(ValueError, "requires"):
            probe(torch.zeros(2, 3, 32, 32))
        with self.assertRaisesRegex(ValueError, "resolutions differ"):
            verify_probe_manifest({"preprocessing": preprocessing_for(64)},
                                  {"preprocessing": preprocessing_for(32)}, "unused")


if __name__ == "__main__":
    unittest.main()
