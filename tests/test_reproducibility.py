"""Exact continuation checks, including optimizer, RNGs, and generated previews."""

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from avatar_diffusion.evaluate_overfit import compare_targets
from avatar_diffusion.reproducibility import capture_rng, restore_rng
from avatar_diffusion.train_unconditional import build_parser, train


def assert_state_equal(test: unittest.TestCase, left, right) -> None:
    if isinstance(left, torch.Tensor):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:
            assert_state_equal(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            assert_state_equal(test, a, b)
    else:
        test.assertEqual(left, right)


class ReproducibilityTests(unittest.TestCase):
    def test_resume_matches_uninterrupted_training_exactly(self) -> None:
        self.check_resume(False)

    def test_conditional_resume_matches_uninterrupted_training_exactly(self) -> None:
        self.check_resume(True)

    def test_partial_caption_resume_matches_uninterrupted_training_exactly(self) -> None:
        self.check_resume(True, partial_captions=True)

    def test_cfg_resume_matches_uninterrupted_training_exactly(self) -> None:
        self.check_resume(True, cfg=True)

    def test_selected_training_resume_matches_exactly_and_rejects_changed_ids(self) -> None:
        self.check_resume(True, selection=True)

    def check_resume(self, conditional, partial_captions=False, cfg=False, selection=False) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pixels = np.full((32, 32, 3), 255, dtype=np.uint8)
            pixels[6:25, 8:24] = [100, 30, 180]
            Image.fromarray(pixels).save(root / "a.png")
            Image.fromarray(np.flip(pixels, axis=0)).save(root / "b.png")
            Image.fromarray(pixels // 2).save(root / "v.png")
            manifest = {"preprocessing": {"image_size": 32}, "records": [
                {"image": "a.png", "split": "train"}, {"image": "b.png", "split": "train"},
                {"image": "v.png", "split": "validation"}]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            common = ["--manifest", str(root / "manifest.json"), "--data-root", str(root),
                      "--images", "2", "--batch-size", "1", "--base-channels", "8",
                      "--timesteps", "25", "--device", "cpu", "--threads", "1", "--checkpoint-every", "2", "--eval-every", "2", "--samples", "2"]
            if selection:
                (root / "selection.json").write_text(json.dumps({"images": ["b.png", "a.png"]}))
                index = common.index("--images")
                common[index:index + 2] = ["--training-selection", str(root / "selection.json")]
            if cfg:
                common += ["--seed", "0"]
                null_batches = [torch.rand((), generator=torch.Generator().manual_seed(200000 + step)).item() < .1
                                for step in range(6)]
                self.assertTrue(any(null_batches[:3]) and any(null_batches[3:]))

            if conditional:
                from avatar_diffusion.captions import Vocabulary, caption_from_attributes
                from avatar_diffusion.data import ATTRIBUTE_VARIANTS
                attributes = {name: 0 for name in ATTRIBUTE_VARIANTS}
                for name in ("a", "b", "v"):
                    (root / f"{name}.csv").write_text("\n".join(
                        f"{key},{attributes[key]},{count}" for key, count in ATTRIBUTE_VARIANTS.items()))
                vocab = Vocabulary.from_training_captions([caption_from_attributes(attributes)])
                (root / "vocab.json").write_text(json.dumps({"tokens": vocab.tokens, "max_length": vocab.max_length}))
                common += ["--conditional", "--vocab", str(root / "vocab.json")]

            def run(output, steps, resume=None, extra=()):
                args = common + ["--output", str(root / output), "--steps", str(steps)]
                if resume:
                    args += ["--resume", str(root / resume / "checkpoint.pt")]
                with contextlib.redirect_stdout(io.StringIO()):
                    if partial_captions or cfg:
                        from avatar_diffusion import train_unconditional
                        if cfg:
                            from experiments.cfg_ablation import main
                            command = ["cfg_ablation", "train"]
                        else:
                            from experiments.partial_caption_ablation import main
                            command = ["partial_caption_ablation", "train", "partial"]
                        with patch.object(sys, "argv", [*command, *args, *extra]), patch.object(
                                train_unconditional, "prepare_batch", train_unconditional.prepare_batch):
                            main()
                        return json.loads((root / output / "metrics.json").read_text())
                    return train(build_parser().parse_args(args + list(extra)))

            uninterrupted = run("full", 6)
            run("partial", 3)
            random.random(), np.random.random(), torch.rand(17)
            resumed = run("resumed", 6, "partial")
            full = torch.load(root / "full/checkpoint.pt", weights_only=True)
            continued = torch.load(root / "resumed/checkpoint.pt", weights_only=True)
            for key in ("model", "optimizer", "rng", "loss_history", "config", "sampler", "batch_sizes"):
                assert_state_equal(self, full[key], continued[key])
            self.assertEqual(uninterrupted["final_validation_mse"], resumed["final_validation_mse"])
            self.assertEqual((root / "full/samples/step-000006.png").read_bytes(), (root / "resumed/samples/step-000006.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "configuration"):
                run("bad", 6, "partial", ["--learning-rate", "0.001"])
            if selection:
                (root / "selection.json").write_text(json.dumps({"images": ["a.png"]}))
                with self.assertRaisesRegex(ValueError, "configuration"):
                    run("bad-selection", 6, "partial")
                (root / "selection.json").write_text(json.dumps({"images": ["a.png", "b.png"]}))
            if conditional:
                metadata_path = root / "a.csv"
                original = metadata_path.read_text()
                metadata_path.write_text(original.replace("hair_color,0,10", "hair_color,1,10"))
                with self.assertRaisesRegex(ValueError, "training data"):
                    run("bad-metadata", 6, "partial")
                metadata_path.write_text(original)
            pixels[0, 0] = 0
            Image.fromarray(pixels).save(root / "a.png")
            with self.assertRaisesRegex(ValueError, "training data"):
                run("bad-data", 6, "partial")

    def test_all_random_states_roundtrip(self) -> None:
        generator = torch.Generator().manual_seed(12)
        state = capture_rng(torch.device("cpu"), generator)

        def draw():
            return [random.random(), np.random.normal(), torch.randn(5), torch.randn(5, generator=generator)]

        expected = draw()
        restore_rng(state, torch.device("cpu"), generator)
        assert_state_equal(self, expected, draw())

    def test_coverage_rejects_noise_and_recognizes_exact_targets(self) -> None:
        targets = torch.ones(2, 3, 32, 32)
        targets[0, :, 8:24, 8:24] = -1
        targets[1, :, 8:24, 8:24] = 0
        samples = torch.cat((targets, torch.ones(1, 3, 32, 32)), dim=0)
        result = compare_targets(samples, targets)
        self.assertEqual(result["matched_counts"], [1, 1])
        self.assertEqual(result["rejected_count"], 1)
        self.assertEqual(result["nearest_counts"], [1, 2])


if __name__ == "__main__":
    unittest.main()
