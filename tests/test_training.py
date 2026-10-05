"""Epoch coverage, held-out boundaries, and fixed validation aggregation."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from avatar_diffusion.dataset import AvatarDataset, EpochBatchSampler
from avatar_diffusion.data import PREPROCESSING
from avatar_diffusion.ddpm import DDPM
from avatar_diffusion.training_metrics import validation_loss


class ZeroDenoiser(torch.nn.Module):
    def forward(self, image, timesteps):
        return torch.zeros_like(image)


class TrainingTests(unittest.TestCase):
    def test_dataset_rejects_incompatible_preprocessing_before_reading_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = root / "manifest.json"
            cases = {
                "image_size": 48,
                "color_mode": "RGBA",
                "transparent_background": "black",
                "resize": "Pillow BILINEAR",
                "normalization": "float32 CHW; pixel / 255",
            }
            invalid_configs = [dict(PREPROCESSING, **{key: value})
                               for key, value in cases.items()]
            invalid_configs.extend({key: value for key, value in PREPROCESSING.items()
                                    if key != missing} for missing in PREPROCESSING)
            invalid_configs.extend([None, dict(PREPROCESSING, unknown_option=True)])
            for config in invalid_configs:
                with self.subTest(preprocessing=config):
                    manifest_path.write_text(json.dumps({
                        "preprocessing": config,
                        "records": [{"image": "unread.png", "split": "train"}],
                    }))
                    with self.assertRaisesRegex(ValueError, "Manifest preprocessing"):
                        AvatarDataset(manifest_path, root, "train")
            manifest_path.write_text(json.dumps({"records": []}))
            with self.assertRaisesRegex(ValueError, "Manifest preprocessing"):
                AvatarDataset(manifest_path, root, "train")

    def test_sampler_covers_epoch_and_resumes_without_skips(self):
        sampler = EpochBatchSampler(5, 2, 42)
        iterator = iter(sampler)
        consumed = []
        for _ in range(2):
            consumed.extend(next(iterator))
            sampler.advance()
        restored = EpochBatchSampler(5, 2, 42)
        restored.load_state_dict(sampler.state_dict())
        remaining = list(restored)
        self.assertEqual(len(remaining), 1)
        self.assertEqual(len(remaining[0]), 1)
        self.assertEqual(sorted(consumed + remaining[0]), list(range(5)))
        self.assertEqual(remaining, list(iterator))
        restored.advance()
        self.assertEqual(restored.state_dict(), {"epoch": 1, "next_batch": 0})
        expected = torch.randperm(5, generator=torch.Generator().manual_seed(43)).tolist()
        self.assertEqual(sum(list(restored), []), expected)

    def test_fixed_validation_is_weighted_and_does_not_touch_training_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for index in range(3):
                name = f"v{index}.png"
                Image.fromarray(np.full((32, 32, 3), index * 50, dtype=np.uint8)).save(root / name)
                records.append({"image": name, "split": "validation"})
            records += [{"image": "unread-test.png", "split": "test"},
                        {"image": "unread-ood.png", "split": "compositional_ood"}]
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"preprocessing": PREPROCESSING.copy(), "records": records}))
            dataset = AvatarDataset(manifest, root, "validation")
            self.assertEqual(len(dataset), 3)
            self.assertEqual(len(dataset.fingerprint()), 64)
            with self.assertRaises(ValueError):
                AvatarDataset(manifest, root, "test")
            model = DDPM(ZeroDenoiser(), 25)
            model.train()
            state = torch.get_rng_state().clone()
            first = validation_loss(model, dataset, 2, 99, torch.device("cpu"))
            second = validation_loss(model, dataset, 3, 99, torch.device("cpu"))
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertTrue(model.training)
            self.assertAlmostEqual(first, second, places=12)
            errors = []
            for index in range(3):
                generator = torch.Generator().manual_seed(99 + index)
                torch.randint(25, (1,), generator=generator)
                errors.append(torch.randn((3, 32, 32), generator=generator).square().double().mean().item())
            self.assertAlmostEqual(first, sum(errors) / 3, places=12)


if __name__ == "__main__":
    unittest.main()
