"""Check paired KID uncertainty against identical and clearly different panels."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from importlib.util import find_spec
import unittest

import torch

from experiments.compare_quality import compare_features, main


@unittest.skipUnless(find_spec("torch_fidelity"), "Requires optional metrics dependencies")
class QualityComparisonTests(unittest.TestCase):
    def test_identical_models_have_zero_difference_and_zero_interval(self):
        generator = torch.Generator().manual_seed(17)
        real, generated = (torch.randn(8, 4, generator=generator) for _ in range(2))
        result = compare_features(real, generated, generated.clone())
        self.assertEqual(result["difference"], 0)
        self.assertEqual(result["paired_95_interval"], [0, 0])

    def test_obvious_distribution_improvement_has_negative_difference(self):
        real = torch.zeros(8, 4)
        result = compare_features(real, torch.ones_like(real), real.clone())
        self.assertLess(result["difference"], 0)
        self.assertLess(result["paired_95_interval"][1], 0)

    def test_different_prompt_counts_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "matching"):
            compare_features(torch.zeros(8, 4), torch.zeros(7, 4), torch.zeros(8, 4))

    def test_same_image_ids_with_different_captions_are_rejected_before_features(self):
        for omit_captions in (False, True):
            with self.subTest(omit_captions=omit_captions), TemporaryDirectory() as directory:
                root = Path(directory)
                shared = {"manifest_sha256": "manifest", "evaluator_sha256": "evaluator",
                          "prompt_ids": ["same-image"], "prompts": ["long curly hair"]}
                candidate = {**shared, "prompts": ["short straight hair"]}
                if omit_captions:
                    candidate.pop("prompts")
                for name, report in (("control", shared), ("candidate", candidate)):
                    (root / f"{name}.json").write_text(json.dumps(report))
                args = ["compare_quality", str(root / "control.json"),
                        str(root / "candidate.json"), "--output", str(root / "out.json")]
                with patch("sys.argv", args), self.assertRaisesRegex(ValueError, "prompts"):
                    main()
                self.assertFalse((root / "out.json").exists())


if __name__ == "__main__":
    unittest.main()
