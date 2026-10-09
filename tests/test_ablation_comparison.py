"""Reject numerical changes and mismatched protocols as evidence of improvement."""

from copy import deepcopy
import unittest

from experiments.compare_ablation import compare


def metrics():
    rows = []
    for prompt in range(4):
        for seed in range(2):
            rows.append({"image": f"{prompt}.png", "seed": seed, "next_seed": 1 - seed,
                         "captions": ["original", "color edit", "shape edit"],
                         "requested": {"face_color": 0, "face_shape": 0},
                         "edited_color": 1, "edited_shape": 1,
                         "color_edit_success": False, "shape_edit_success": False,
                         "original_color_correct": [True, True], "original_shape_correct": [True, True],
                         "color_edit_preserves_shape": True, "shape_edit_preserves_color": True,
                         "color_edit_rmse": .01, "shape_edit_rmse": .01, "seed_change_rmse": .1})
    return {"manifest_sha256": "manifest", "attribute_probe_sha256": "probe",
            "evaluator_sha256": "evaluator", "training_config_sha256": "config",
            "training_steps": 3000, "training_examples_seen": 48000,
            "generation_seeds": [0, 1], "split": "validation", "rows": rows,
            "model_parameters": 100}


class AblationComparisonTests(unittest.TestCase):
    def test_changed_captions_are_rejected_in_a_model_comparison(self):
        control = metrics()
        candidate = deepcopy(control)
        for row in candidate["rows"]:
            row["captions"][0] = "a different request"
            row["color_edit_success"] = True
        with self.assertRaisesRegex(ValueError, "captions differ"):
            compare(control, candidate)

    def test_missing_declared_seed_pairs_are_rejected_even_in_both_reports(self):
        control = metrics()
        candidate = deepcopy(control)
        control["rows"] = [row for row in control["rows"] if row["seed"] == 0]
        candidate["rows"] = [row for row in candidate["rows"] if row["seed"] == 0]
        with self.assertRaisesRegex(ValueError, "declared seeds"):
            compare(control, candidate)

    def test_caption_style_change_must_be_explicit_and_recorded(self):
        control = metrics()
        candidate = deepcopy(control)
        for row in candidate["rows"]:
            row["captions"] = ["short original", "short color edit", "short shape edit"]
        self.assertTrue(compare(control, candidate, caption_intervention=True)["caption_intervention"])

    def test_next_seed_must_be_in_the_declared_panel(self):
        control = metrics()
        candidate = deepcopy(control)
        for report in (control, candidate):
            report["rows"][0]["next_seed"] = 100
        with self.assertRaisesRegex(ValueError, "Next seed"):
            compare(control, candidate)

    def test_changed_pixels_without_correct_edits_cannot_pass(self):
        control = metrics()
        candidate = deepcopy(control)
        for row in candidate["rows"]:
            row["color_edit_rmse"] = .2
        self.assertFalse(compare(control, candidate)["pilot_passed"])

    def test_semantic_gain_passes_only_with_preservation_and_diversity(self):
        control = metrics()
        candidate = deepcopy(control)
        for row in candidate["rows"]:
            row["color_edit_success"] = True
        self.assertTrue(compare(control, candidate)["pilot_passed"])
        for row in candidate["rows"]:
            row["seed_change_rmse"] = .01
        self.assertFalse(compare(control, candidate)["pilot_passed"])

    def test_different_edit_targets_cannot_be_compared(self):
        control = metrics()
        candidate = deepcopy(control)
        candidate["rows"][0]["edited_color"] = 2
        with self.assertRaisesRegex(ValueError, "targets differ"):
            compare(control, candidate)

    def test_better_edits_do_not_excuse_worse_original_prompt_accuracy(self):
        control = metrics()
        candidate = deepcopy(control)
        for row in candidate["rows"]:
            row["color_edit_success"] = True
            row["original_color_correct"] = [False, False]
        result = compare(control, candidate)
        self.assertTrue(result["checks"]["color_semantic_improvement"])
        self.assertFalse(result["checks"]["original_prompt_accuracy_preserved"])
        self.assertFalse(result["pilot_passed"])

    def test_different_training_budgets_are_rejected(self):
        control = metrics()
        candidate = deepcopy(control)
        candidate["training_examples_seen"] += 16
        with self.assertRaisesRegex(ValueError, "training_examples_seen"):
            compare(control, candidate)

    def test_parameter_allowance_still_requires_semantic_improvement(self):
        control = metrics()
        candidate = deepcopy(control)
        candidate["model_parameters"] = 102
        self.assertFalse(compare(control, candidate, 1.02)["pilot_passed"])
        for row in candidate["rows"]:
            row["color_edit_success"] = True
        self.assertFalse(compare(control, candidate)["pilot_passed"])
        self.assertTrue(compare(control, candidate, 1.02)["pilot_passed"])
        candidate["model_parameters"] = 103
        self.assertFalse(compare(control, candidate, 1.02)["pilot_passed"])

    def test_duration_comparison_explicitly_records_larger_matched_batch_budget(self):
        control = metrics()
        candidate = deepcopy(control)
        candidate.update(training_steps=8000, training_examples_seen=128000)
        with self.assertRaisesRegex(ValueError, "training_steps"):
            compare(control, candidate)
        result = compare(control, candidate, training_duration=True)
        self.assertEqual(result["training_budget"]["candidate_steps"], 8000)
        self.assertEqual(result["training_budget"]["intervention"], "duration")
        self.assertFalse(result["pilot_passed"])

    def test_duration_comparison_rejects_different_batch_size_or_model(self):
        control = metrics()
        candidate = deepcopy(control)
        candidate.update(training_steps=8000, training_examples_seen=128001)
        with self.assertRaisesRegex(ValueError, "examples per update"):
            compare(control, candidate, training_duration=True)
        candidate["training_examples_seen"] = 128000
        candidate["model_parameters"] = 101
        with self.assertRaisesRegex(ValueError, "identical model size"):
            compare(control, candidate, training_duration=True)

    def test_duration_comparison_rejects_equal_or_smaller_budget_and_changed_config(self):
        control = metrics()
        candidate = deepcopy(control)
        with self.assertRaisesRegex(ValueError, "more updates"):
            compare(control, candidate, training_duration=True)
        candidate.update(training_steps=8000, training_examples_seen=128000, training_config_sha256="different")
        with self.assertRaisesRegex(ValueError, "training_config_sha256"):
            compare(control, candidate, training_duration=True)

    def test_seeds_remain_inside_their_prompt_during_bootstrap(self):
        control = metrics()
        candidate = deepcopy(control)
        # Half of the prompts improve on every seed; the others never improve.
        for row in candidate["rows"]:
            row["color_edit_success"] = int(row["image"][0]) < 2
        result = compare(control, candidate)
        self.assertEqual(result["prompts"], 4)
        self.assertEqual(result["metrics"]["color_edit_success"]["paired_95_interval"], [0., 1.])
        self.assertFalse(result["pilot_passed"])
