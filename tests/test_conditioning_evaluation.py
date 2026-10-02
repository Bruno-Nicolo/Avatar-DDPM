"""Keep ordinary/OOD prompt selection and one-attribute edits inside their contracts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch.utils.data import TensorDataset

from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.evaluate_conditioning import alternate, choose_prompts, validation_caption_effect


class ConditioningEvaluationTests(unittest.TestCase):
    def test_caption_cycling_crosses_batches_and_changes_singleton_tail(self):
        images = torch.zeros(17, 3, 32, 32)
        ids = torch.arange(17)[:, None]
        valid = torch.ones_like(ids, dtype=torch.bool)
        dataset = TensorDataset(images, ids, valid)
        dataset.encoded = list(zip(ids, valid))
        encoder = Mock(side_effect=lambda ids, valid: (ids, valid))
        predict = Mock(side_effect=lambda images, steps, context: torch.zeros_like(images))
        model = SimpleNamespace(
            denoiser=SimpleNamespace(encode_text=encoder), betas=torch.zeros(25),
            noisy_image=lambda clean, steps, noise: noise, predict=predict,
        )

        result = validation_caption_effect(model, dataset)

        correct_ids = torch.cat([encoder.call_args_list[index].args[0] for index in (0, 2)])
        cycled_ids = torch.cat([encoder.call_args_list[index].args[0] for index in (1, 3)])
        self.assertEqual(correct_ids.flatten().tolist(), list(range(17)))
        self.assertEqual(cycled_ids.flatten().tolist(), [16, *range(16)])
        self.assertTrue((correct_ids != cycled_ids).all())
        for index in (0, 2):
            correct, cycled = predict.call_args_list[index:index + 2]
            self.assertTrue(torch.equal(correct.args[0], cycled.args[0]))
            self.assertTrue(torch.equal(correct.args[1], cycled.args[1]))
        self.assertEqual(result["shuffled_to_correct_mse_ratio"], 1.0)
        self.assertEqual(result["caption_permutation"], "previous_image_in_sorted_validation_split")

    def test_caption_cycling_rejects_single_image(self):
        with self.assertRaisesRegex(ValueError, "at least two validation images"):
            validation_caption_effect(None, [None])

    def test_balanced_holdout_selection_and_train_seen_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split, color, shape, count in (
                ("train", 0, 0, 1), ("train", 1, 0, 1), ("train", 0, 1, 1),
                ("test", 2, 2, 3), ("compositional_ood", 0, 4, 3),
                ("compositional_ood", 4, 6, 3),
            ):
                for index in range(count):
                    name = f"{split}-{color}-{shape}-{index}.png"
                    attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
                    attrs["face_color"], attrs["face_shape"] = color, shape
                    (root / name.replace(".png", ".csv")).write_text("\n".join(
                        f"{field},{value},{ATTRIBUTE_VARIANTS[field]}" for field, value in attrs.items()))
                    rows.append({"image": name, "split": split})
            manifest = {"records": rows, "split": {"heldout_pairs": [[0, 4], [4, 6]]}}
            first = choose_prompts(manifest, root, 42, ordinary=2, per_ood_pair=2)
            self.assertEqual(first, choose_prompts(manifest, root, 42, ordinary=2, per_ood_pair=2))
            self.assertEqual([group for group, _ in first],
                             ["ordinary_test"] * 2 + ["ood_0_4"] * 2 + ["ood_4_6"] * 2)
            self.assertEqual(len({name for _, name in first}), 6)
            excluded = {name for _, name in first}
            remaining = choose_prompts(manifest, root, 42, ordinary=1, per_ood_pair=1,
                                       excluded=excluded)
            self.assertTrue(all(name not in excluded for _, name in remaining))
            seen = {(0, 0), (1, 0), (0, 1)}
            self.assertEqual(alternate(0, 11, 0, seen, "face_color"), 1)
            self.assertEqual(alternate(0, 11, 0, seen, "face_color", "distant"), 1)
            self.assertEqual(alternate(0, 7, 0, seen, "face_shape"), 1)
            self.assertEqual(alternate(0, 7, 0, seen | {(0, 5)}, "face_shape", "distant"), 5)
            self.assertEqual(alternate(1, 11, 0, seen, "face_color", "distant"), 0)
            with self.assertRaisesRegex(ValueError, "Unknown edit policy"):
                alternate(0, 11, 0, seen, "face_color", "invalid")
            with self.assertRaises(ValueError):
                alternate(0, 11, 6, seen, "face_color")


if __name__ == "__main__":
    unittest.main()
