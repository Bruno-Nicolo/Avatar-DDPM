"""The shape-control gate must reject unchanged class predictions and color drift."""

import copy
import unittest

from avatar_diffusion.compare_dual_attention import screening_gate


class DualAttentionGateTests(unittest.TestCase):
    def test_gate_requires_joint_shape_change_target_match_and_color_retention(self):
        row = {"shape_edit_correct": True, "shape_edit_changes_prediction": True,
               "original_color_correct": [True, True],
               "predicted": [{"face_color": 2}, {}, {}, {"face_color": 2}]}
        metrics = {"selection_split": "validation", "rows": [copy.deepcopy(row) for _ in range(32)],
                   "validation_caption_effect": {"shuffled_to_correct_mse_ratio": 1.04}}
        self.assertTrue(screening_gate(metrics)["passed"])
        for item in metrics["rows"]:
            item["shape_edit_changes_prediction"] = False
        self.assertEqual(screening_gate(metrics)["joint_shape_response_and_color_retention"], 0)
        self.assertFalse(screening_gate(metrics)["passed"])
        for item in metrics["rows"]:
            item["shape_edit_changes_prediction"] = True
            item["predicted"][3]["face_color"] = 3
        self.assertFalse(screening_gate(metrics)["passed"])
        with self.assertRaises(ValueError):
            screening_gate({**metrics, "selection_split": "test"})


if __name__ == "__main__":
    unittest.main()
