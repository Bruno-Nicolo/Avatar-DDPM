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
from avatar_diffusion.train import build_parser, train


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

    def test_color_loss_resume_matches_uninterrupted_exactly(self):
        self.check_resume(True, color_teacher=True)

    def test_semantic_loss_resume_matches_uninterrupted_exactly(self):
        self.check_resume(True, semantic_teacher=True)

    def test_partial_semantic_phase_resume_matches_exactly(self):
        self.check_resume(True, semantic_teacher=True, semantic_partial=True, initialized=True)

    def test_semantic_alpha_floor_resume_matches_exactly(self):
        self.check_resume(True, semantic_teacher=True, semantic_partial=True, initialized=True, semantic_floor=True)

    def test_covered_caption_resume_matches_exactly(self):
        self.check_resume(True, semantic_teacher=True, semantic_partial=True, initialized=True,
                          semantic_floor=True, semantic_coverage=True)

    def test_practical_caption_sampling_resume_matches_exactly(self):
        self.check_resume(True, semantic_teacher=True, semantic_partial=True, initialized=True,
                          semantic_floor=True, semantic_practical=True, conditioning_sampling=True)

    def test_conditioning_sampling_resume_matches_exactly(self):
        self.check_resume(True, semantic_teacher=True, semantic_partial=True, initialized=True,
                          semantic_floor=True, semantic_coverage=True, conditioning_sampling=True)

    def check_resume(self, conditional, partial_captions=False, cfg=False, selection=False, color_teacher=False,
                     semantic_teacher=False, device="cpu", semantic_partial=False, initialized=False, semantic_floor=False,
                     semantic_coverage=False, conditioning_sampling=False, semantic_practical=False) -> None:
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
            if semantic_teacher:
                Image.fromarray(np.flip(pixels, axis=1)).save(root / "c.png")
                manifest["records"].append({"image": "c.png", "split": "train"})
            (root / "manifest.json").write_text(json.dumps(manifest))
            common = ["--manifest", str(root / "manifest.json"), "--data-root", str(root),
                      "--images", "2", "--batch-size", "1", "--base-channels", "8",
                      "--timesteps", "25", "--device", device, "--threads", "1", "--checkpoint-every", "2", "--eval-every", "2", "--samples", "2"]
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
                if semantic_practical:
                    attributes['hair'] = 40
                for name in (("a", "b", "c", "v") if semantic_teacher else ("a", "b", "v")):
                    image_attributes = dict(attributes)
                    if semantic_partial and name == 'b':
                        image_attributes['facial_hair'] = ATTRIBUTE_VARIANTS['facial_hair'] - 1
                    if semantic_practical and name == 'b':
                        image_attributes['hair'] = 18
                    (root / f"{name}.csv").write_text("\n".join(
                        f"{key},{image_attributes[key]},{count}" for key, count in ATTRIBUTE_VARIANTS.items()))
                vocab = Vocabulary.from_training_captions([caption_from_attributes(attributes),
                    caption_from_attributes(dict(attributes, facial_hair=ATTRIBUTE_VARIANTS['facial_hair'] - 1)),
                    caption_from_attributes(dict(attributes, hair=18 if semantic_practical else attributes['hair'],
                                                facial_hair=ATTRIBUTE_VARIANTS['facial_hair'] - 1))])
                (root / "vocab.json").write_text(json.dumps({"tokens": vocab.tokens, "max_length": vocab.max_length}))
                common += ["--conditional", "--vocab", str(root / "vocab.json")]

            if color_teacher:
                from avatar_diffusion.attribute_probe import AttributeProbe
                torch.save({"activation": "gelu", "role": "color_training_teacher",
                            "validation_color_accuracy": .95, "model": AttributeProbe().state_dict()}, root / "teacher.pt")
                common += ["--color-teacher", str(root / "teacher.pt"), "--color-weight", "0.01"]

            if semantic_teacher:
                import hashlib
                from avatar_diffusion.attribute_conditioning import SemanticProbe, LABELS, ARCHITECTURE
                from avatar_diffusion.dataset import AvatarDataset
                from avatar_diffusion.captions import Vocabulary
                dataset = AvatarDataset(root / "manifest.json", root, "train", vocabulary=Vocabulary.load(root / "vocab.json"))
                torch.save({"role": "semantic_training_teacher", "labels": LABELS, "architecture": ARCHITECTURE,
                            "eligible": {field: True for field in LABELS}, "model": SemanticProbe().state_dict(),
                            "training_images": dataset.names, "train_fingerprint": dataset.fingerprint(),
                            "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()}, root / "semantic.pt")
                common += ["--attribute-teacher", str(root / "semantic.pt"), "--attribute-weights",
                           json.dumps({field: .01 for field in LABELS} if semantic_practical else {"face_color": .01, "hair": .01}), "--cache-images"]

            def run(output, steps, resume=None, extra=()):
                args = common + ["--output", str(root / output), "--steps", str(steps)]
                if resume:
                    args += ["--resume", str(root / resume / "checkpoint.pt")]
                with contextlib.redirect_stdout(io.StringIO()):
                    if partial_captions or cfg:
                        from avatar_diffusion import train as trainer
                        if cfg:
                            from experiments.cfg_ablation import main
                            command = ["cfg_ablation", "train"]
                        else:
                            from experiments.partial_caption_ablation import main
                            command = ["partial_caption_ablation", "train", "partial"]
                        with patch.object(sys, "argv", [*command, *args, *extra]), patch.object(
                                trainer, "prepare_batch", trainer.prepare_batch):
                            main()
                        return json.loads((root / output / "metrics.json").read_text())
                    return train(build_parser().parse_args(args + list(extra)))

            if initialized:
                import hashlib
                run('parent', 1)
                path = root / 'parent/checkpoint.pt'
                common += ['--initialize-from', str(path), '--initialize-sha256', hashlib.sha256(path.read_bytes()).hexdigest()]
                from avatar_diffusion.initialization import initialize_model
                parent = torch.load(path, weights_only=True)
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    initialize_model(None, path, '0' * 64, parent['config'], parent['training_images'], parent['validation_images'])
                bad = dict(parent['config'], architecture='wrong')
                with self.assertRaisesRegex(ValueError, 'architecture'):
                    initialize_model(None, path, hashlib.sha256(path.read_bytes()).hexdigest(), bad,
                                     parent['training_images'], parent['validation_images'])
            if semantic_partial:
                common += ['--training-captions', 'practical' if semantic_practical else 'covered' if semantic_coverage else 'partial']
            if semantic_floor:
                common += ['--attribute-alpha-floor', '0.001']
            if conditioning_sampling:
                common += ['--balance-conditioning-sampling']
            uninterrupted = run("full", 6)
            run("partial", 3)
            random.random(), np.random.random(), torch.rand(17)
            resumed = run("resumed", 6, "partial")
            full = torch.load(root / "full/checkpoint.pt", weights_only=True)
            continued = torch.load(root / "resumed/checkpoint.pt", weights_only=True)
            if semantic_teacher:
                self.assertEqual(full["training_images"], ["a.png", "b.png"])
                self.assertEqual(full["config"]["attribute_conditioning"]["teacher_training_images"], 3)
                teacher_path = root / "semantic.pt"
                original_teacher = torch.load(teacher_path, weights_only=True)
                corrupted_teacher = dict(original_teacher)
                corrupted_teacher["training_images"] = [*original_teacher["training_images"], "v.png"]
                torch.save(corrupted_teacher, teacher_path)
                with self.assertRaisesRegex(ValueError, "different training data"):
                    run("validation-leak", 1)
                torch.save(original_teacher, teacher_path)
            for key in ("model", "optimizer", "rng", "loss_history", "config", "sampler", "batch_sizes"):
                assert_state_equal(self, full[key], continued[key])
            if conditioning_sampling:
                mismatch = build_parser().parse_args(common + ['--output',str(root/'changed-sampler'),
                    '--steps','6','--resume',str(root/'partial/checkpoint.pt')])
                mismatch.balance_conditioning_sampling = False
                with self.assertRaisesRegex(ValueError, 'configuration'):
                    train(mismatch)
            if semantic_floor:
                with self.assertRaisesRegex(ValueError, 'configuration'):
                    run('changed-alpha-floor', 6, 'partial', ['--attribute-alpha-floor', '0.002'])
            if color_teacher:
                with contextlib.redirect_stdout(io.StringIO()):
                    train(build_parser().parse_args(common[:-4] + ["--output", str(root / "control"), "--steps", "1"]))
                control = torch.load(root / "control/checkpoint.pt", weights_only=True)
                self.assertEqual(full["config"]["initial_model_sha256"], control["config"]["initial_model_sha256"])
                with self.assertRaisesRegex(ValueError, "configuration"):
                    run("bad-color-weight", 6, "partial", ["--color-weight", "0.02"])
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
