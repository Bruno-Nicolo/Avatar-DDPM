"""Pilot selection keeps all held-out evaluation records and balances seen pairs."""

import json
import tempfile
import unittest

from avatar_diffusion.data import PREPROCESSING
from pathlib import Path

from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.data import ATTRIBUTE_VARIANTS
from avatar_diffusion.evaluate_conditioning import verify_probe_manifest
from avatar_diffusion.prepare_conditioning_pilot import prepare


class PilotSelectionTests(unittest.TestCase):
    def test_hair_weighting_preserves_pair_quotas_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for color in (0, 1):
                for index in range(23):
                    name = f"train-{color}-{index}.png"
                    attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
                    attrs["face_color"] = color
                    attrs["hair"] = 1 if index >= 20 else 0
                    (root / name.replace(".png", ".csv")).write_text("\n".join(
                        f"{field},{value},{ATTRIBUTE_VARIANTS[field]}" for field, value in attrs.items()))
                    rows.append({"image": name, "split": "train"})
            for index in range(3):
                rows.append({"image": f"validation-{index}.png", "split": "validation"})
            source = root / "source.json"
            source.write_text(json.dumps({"preprocessing": PREPROCESSING.copy(), "records": rows}))
            baseline = root / "baseline.json"
            weighted = root / "weighted.json"
            prepare(source, root, baseline, train_count=10, validation_count=2, seed=42)
            prepare(source, root, weighted, train_count=10, validation_count=2, seed=42,
                    hair_balance=True, validation_manifest=baseline)
            selected = json.loads(weighted.read_text())["records"]
            reference = json.loads(baseline.read_text())["records"]
            self.assertEqual({row["image"] for row in selected if row["split"] == "validation"},
                             {row["image"] for row in reference if row["split"] == "validation"})
            self.assertEqual([sum(row["image"].startswith(f"train-{color}-") for row in selected)
                              for color in (0, 1)], [5, 5])
            rare = lambda records: sum(row["split"] == "train" and
                                       int(row["image"].removesuffix(".png").split("-")[-1]) >= 20
                                       for row in records)
            self.assertGreater(rare(selected), rare(reference))

    def test_balanced_train_subset_and_unchanged_heldout_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split, pair, count in (("train", (0, 0), 4), ("train", (1, 1), 4),
                                       ("validation", (0, 1), 2), ("test", (1, 0), 2),
                                       ("compositional_ood", (0, 4), 2)):
                for index in range(count):
                    name = f"{split}-{pair[0]}-{pair[1]}-{index}.png"
                    attrs = {field: 0 for field in ATTRIBUTE_VARIANTS}
                    attrs["face_color"], attrs["face_shape"] = pair
                    attrs["hair"] = 68 if split == "validation" else 0
                    (root / name.replace(".png", ".csv")).write_text("\n".join(
                        f"{field},{value},{ATTRIBUTE_VARIANTS[field]}" for field, value in attrs.items()))
                    rows.append({"image": name, "split": split})
            original = {"preprocessing": PREPROCESSING.copy(),
                        "split": {"heldout_pairs": [[0, 4]]}, "records": rows}
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(original))
            output = root / "pilot.json"
            hair_vocab = root / "hair-vocab.json"
            summary = prepare(manifest, root, output, train_count=4, validation_count=1, seed=42,
                              face_pair_hair_vocab=hair_vocab)
            self.assertEqual(summary["seen_training_pairs"], 2)
            self.assertEqual(summary["test_images"], 2)
            self.assertEqual(summary["compositional_ood_images"], 2)
            pilot = json.loads(output.read_text())
            self.assertEqual(sum(row["split"] == "train" for row in pilot["records"]), 4)
            self.assertEqual(sum(row["split"] == "validation" for row in pilot["records"]), 1)
            self.assertIn("bald", Vocabulary.load(hair_vocab).tokens)
            self.assertNotIn("bun", Vocabulary.load(hair_vocab).tokens)
            verify_probe_manifest(pilot, original, pilot["pilot_subset"]["source_manifest_sha256"])
            altered = json.loads(output.read_text())
            altered["records"] = [row for row in altered["records"] if row["split"] != "test"]
            with self.assertRaisesRegex(ValueError, "held-out"):
                verify_probe_manifest(altered, original, pilot["pilot_subset"]["source_manifest_sha256"])


if __name__ == "__main__":
    unittest.main()
