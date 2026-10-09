"""Keep ordinary/OOD prompt selection and one-attribute edits inside their contracts."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.evaluate_conditioning import alternate, choose_prompts, save_examples, summarize


class ConditioningEvaluationTests(unittest.TestCase):
    def test_contact_sheet_labels_the_actual_requested_seeds(self):
        rows = [{"group": "validation", "seed": 5, "next_seed": 17,
                 "requested": {"face_color": 0, "face_shape": 0}}]
        with tempfile.TemporaryDirectory() as directory, patch(
                "avatar_diffusion.evaluate_conditioning.ImageDraw.Draw") as drawing:
            save_examples(rows, torch.zeros(4, 3, 32, 32), [torch.zeros(3, 32, 32)],
                          Path(directory) / "examples.png")
            headings = [call.args[1] for call in drawing.return_value.text.call_args_list[:5]]
            self.assertEqual(headings, ["real", "prompt s5", "color edit", "shape edit", "prompt s17"])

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
                             ["test"] * 2 + ["ood_0_4"] * 2 + ["ood_4_6"] * 2)
            self.assertEqual(len({name for _, name in first}), 6)
            seen = {(0, 0), (1, 0), (0, 1)}
            self.assertEqual(alternate(0, 11, 0, seen, "face_color"), 1)
            self.assertEqual(alternate(0, 7, 0, seen, "face_shape"), 1)
            with self.assertRaises(ValueError):
                alternate(0, 11, 6, seen, "face_color")

    def test_validation_selection_never_reads_test_or_ood_metadata(self):
        manifest = {"records": [
            {"image": f"{split}-{i}.png", "split": split}
            for split in ("validation", "test", "compositional_ood") for i in range(4)
        ]}
        # No CSVs or held-out definition exist: validation must not access them.
        with tempfile.TemporaryDirectory() as directory:
            selected = choose_prompts(manifest, Path(directory), 42, 3, 16, "validation")
            self.assertEqual(len(selected), 3)
            self.assertTrue(all(group == "validation" and name.startswith("validation-")
                                for group, name in selected))
            self.assertEqual(selected, choose_prompts(manifest, Path(directory), 42, 3, 16, "validation"))

    def test_semantic_success_is_separate_from_any_prediction_change(self):
        rows = []
        for seed in range(8):
            rows.append({
                "image": "same-prompt.png", "color_edit_success": False,
                "shape_edit_success": True, "color_edit_preserves_shape": True,
                "shape_edit_preserves_color": False,
                "original_color_correct": [False, False], "original_shape_correct": [True, True],
                "color_edit_correct": False, "shape_edit_correct": True,
                "color_edit_changes_prediction": True, "shape_edit_changes_prediction": True,
                "color_edit_rmse": .01, "shape_edit_rmse": .02, "seed_change_rmse": .1,
                "predicted": [{"face_color": 2, "face_shape": 4}],
            })
        result = summarize(rows)
        self.assertEqual(result["prompts"], 1)
        self.assertEqual(result["unique_samples"], 24)
        self.assertEqual(result["color_edit_prediction_change_rate"], 1)
        self.assertEqual(result["color_edit_success_rate"], 0)
        self.assertEqual(result["shape_edit_success_rate"], 1)
        self.assertEqual(result["shape_edit_preserves_color"], 0)


if __name__ == "__main__":
    unittest.main()
