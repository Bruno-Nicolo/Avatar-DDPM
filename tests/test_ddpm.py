"""Checks for the unconditional model and its saved-split input boundary."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from avatar_diffusion.data import PREPROCESSING
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.dataset import AvatarDataset


class DDPMTests(unittest.TestCase):
    def test_forward_loss_and_reverse_chain(self) -> None:
        torch.manual_seed(7)
        model = DDPM(UNet(base_channels=8), timesteps=25)
        self.assertLess(model.cumulative_alphas[-1].item(), 0.01)
        clean = torch.zeros(2, 3, 32, 32)
        noise = torch.randn_like(clean)
        steps = torch.tensor([0, 3])
        noisy = model.noisy_image(clean, steps, noise)
        expected = (1 - model.cumulative_alphas[steps, None, None, None]).sqrt() * noise
        torch.testing.assert_close(noisy, expected)
        loss = model.loss(clean, steps, noise)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.denoiser.input.weight.grad)
        generated = model.sample(2, torch.device("cpu"))
        self.assertEqual(generated.shape, clean.shape)
        self.assertTrue(torch.isfinite(generated).all())
        self.assertLessEqual(generated.max().item(), 1)
        self.assertGreaterEqual(generated.min().item(), -1)

    def test_overfit_input_uses_training_split_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in (("train.png", 20), ("ood.png", 220)):
                Image.fromarray(np.full((32, 32, 3), value, dtype=np.uint8)).save(root / name)
            manifest = {
                "preprocessing": PREPROCESSING.copy(),
                "records": [
                    {"image": "ood.png", "split": "compositional_ood"},
                    {"image": "train.png", "split": "train"},
                ],
            }
            (root / "manifest.json").write_text(json.dumps(manifest))
            dataset = AvatarDataset(root / "manifest.json", root, "train", 1)
            names, images = dataset.names, torch.stack([dataset[0]])
            self.assertEqual(names, ["train.png"])
            self.assertEqual(images.shape, (1, 3, 32, 32))
            self.assertLess(images.max().item(), 0)


if __name__ == "__main__":
    unittest.main()
