"""Prepare label-hidden real validation images to calibrate visual shape scoring."""

import argparse
import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

from avatar_diffusion.data import load_image, read_attributes
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.evaluate_shape_visual import save_references


def select_examples(manifest: dict, data_root: Path, excluded: set[str]) -> list[dict]:
    """Select three unseen validation images per shape, then shuffle with seed 42."""
    groups = {shape: [] for shape in range(7)}
    for row in sorted(manifest["records"], key=lambda row: row["image"]):
        if row["split"] != "validation" or row["image"] in excluded:
            continue
        attrs = read_attributes((data_root / row["image"]).with_suffix(".csv"))
        groups[attrs["face_shape"]].append(row["image"])
    rng = random.Random(42)
    chosen = []
    for shape, names in groups.items():
        if len(names) < 3:
            raise ValueError(f"Need three eligible validation images for shape {shape}")
        chosen.extend({"image": name, "actual_shape": shape} for name in rng.sample(names, 3))
    rng.shuffle(chosen)
    return [{"id": f"r{index:02d}", **row} for index, row in enumerate(chosen)]


def score_review(rows: list[dict], judgments: dict) -> dict:
    """Count abstentions separately; report accuracy over all and judged examples."""
    if set(judgments) != {row["id"] for row in rows} or not rows:
        raise ValueError("Review must contain exactly all selected IDs")
    matrix = [[0] * 8 for _ in range(7)]
    for row in rows:
        prediction = judgments[row["id"]]
        if prediction is not None and (type(prediction) is not int or not 0 <= prediction < 7):
            raise ValueError("A shape judgment must be an integer 0–6 or null")
        matrix[row["actual_shape"]][7 if prediction is None else prediction] += 1
    correct = sum(matrix[index][index] for index in range(7))
    unjudgeable = sum(row[7] for row in matrix)
    judged = len(rows) - unjudgeable
    return {"count": len(rows), "correct": correct, "incorrect": judged - correct,
            "unjudgeable": unjudgeable, "coverage": judged / len(rows),
            "confirmed_correct_fraction_all": correct / len(rows),
            "accuracy_judged": correct / judged if judged else None,
            "confusion_matrix_axes": "true rows 0–6; predicted columns 0–6, then unjudgeable",
            "confusion_matrix": matrix}


def prepare(manifest_path: Path, data_root: Path, baseline_path: Path, audit_path: Path, output: Path) -> dict:
    """Reuse training references and exclude real validation images previously shown."""
    manifest_bytes = manifest_path.read_bytes()
    baseline = json.loads(baseline_path.read_text())
    audit = json.loads(audit_path.read_text())
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if baseline["manifest_sha256"] != manifest_hash or audit["manifest_sha256"] != manifest_hash:
        raise ValueError("Calibration and existing reference manifests differ")
    dataset = AvatarDataset(manifest_path, data_root, "validation")
    excluded = {row["image"] for row in baseline["cases"]}
    for group in audit["shape_visual_examples"]:
        excluded.update(group["errors"])
        excluded.update(name for name in (group["actual_control"], group["predicted_control"]) if name)
    manifest = json.loads(manifest_bytes)
    rows = select_examples(manifest, data_root, excluded)
    splits = {row["image"]: row["split"] for row in manifest["records"]}
    references = baseline["training_references"]
    if any(splits.get(name) != "train" for names in references.values() for name in names):
        raise ValueError("Calibration references must come from training")
    names = sorted({row["image"] for row in rows} | {name for group in references.values() for name in group})
    selection = {"manifest_sha256": manifest_hash, "baseline_selection_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
                 "selection_seed": 42, "split": "validation", "excluded_images": sorted(excluded),
                 "rows": rows, "training_references": references,
                 "sources": {name: {"image_sha256": hashlib.sha256((data_root / name).read_bytes()).hexdigest(),
                                    "metadata_sha256": hashlib.sha256((data_root / name).with_suffix(".csv").read_bytes()).hexdigest()}
                             for name in names}}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "selection.json"
    if path.exists() and json.loads(path.read_text()) != selection:
        raise ValueError("Output already contains a different calibration selection")
    path.write_text(json.dumps(selection, indent=2) + "\n")
    sheet = Image.new("RGB", (3 * 120, 7 * 128), "white")
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(rows):
        x, y = (index % 3) * 120, (index // 3) * 128
        draw.text((x + 8, y + 4), row["id"], fill="black")
        image = load_image(data_root / row["image"], dataset.image_size).resize((96, 96), Image.Resampling.NEAREST)
        sheet.paste(image, (x + 8, y + 20))
    sheet.save(output / "blind.png")
    save_references(references, data_root, output / "references.png", dataset.image_size)
    print(f"Prepared {len(rows)} label-hidden validation images in {output}")
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--baseline", type=Path, default=Path("checkpoints/conditional-shape-validation-step5000/selection.json"))
    parser.add_argument("--audit", type=Path, default=Path("docs/attribute-probe-validation-metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/shape-real-calibration"))
    parser.add_argument("--review", type=Path, help="Optional saved review with a judgments mapping from IDs to classes or null")
    args = parser.parse_args()
    selection = prepare(args.manifest, args.data_root, args.baseline, args.audit, args.output)
    if args.review:
        review = json.loads(args.review.read_text())
        for key, name in (("selection_sha256", "selection.json"), ("blind_sheet_sha256", "blind.png"),
                          ("reference_sheet_sha256", "references.png")):
            if review.get(key) != hashlib.sha256((args.output / name).read_bytes()).hexdigest():
                raise ValueError("Review and calibration selection or inspection sheets differ")
        result = score_review(selection["rows"], review["judgments"])
        result["review_sha256"] = hashlib.sha256(args.review.read_bytes()).hexdigest()
        (args.output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
