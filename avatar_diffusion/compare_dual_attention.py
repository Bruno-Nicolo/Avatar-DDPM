"""Check the matched validation comparison and predefined dual-attention gate."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.evaluate_shape_visual import _image


def screening_gate(metrics: dict) -> dict:
    """Require a joint shape response and color retention, not target accuracy alone."""
    rows = metrics["rows"]
    if len(rows) != 32 or metrics["selection_split"] != "validation":
        raise ValueError("This pilot requires the fixed 32-prompt validation evaluation")
    joint = sum(row["shape_edit_correct"]
                and row["shape_edit_changes_prediction"]
                and row["predicted"][3]["face_color"] == row["predicted"][0]["face_color"]
                for row in rows)
    original_color = sum(sum(row["original_color_correct"]) for row in rows)
    ratio = metrics["validation_caption_effect"]["shuffled_to_correct_mse_ratio"]
    return {"joint_shape_response_and_color_retention": joint,
            "original_color_matches": original_color, "shuffled_to_correct_mse_ratio": ratio,
            "passed": joint >= 16 and original_color >= 20 and ratio > 1.03}


def save_comparison_sheets(metrics: list[dict], paths: tuple[Path, Path], output: Path) -> None:
    """Show all original/shape-edit pairs for both models with shared seed zero."""
    tensors = [torch.load(path.parent / "samples.pt", map_location="cpu", weights_only=True) for path in paths]
    if any(samples.shape != (128, 3, 32, 32) for samples in tensors):
        raise ValueError("Expected four samples for each of the 32 validation prompts")
    for page in range(4):
        sheet = Image.new("RGB", (4 * 112, 40 + 8 * 132), "white")
        draw = ImageDraw.Draw(sheet)
        for column, heading in enumerate(("8x8 original", "8x8 shape edit", "16+8 original", "16+8 shape edit")):
            draw.text((column * 112 + 4, 8), heading, fill="black")
        for row_index in range(8):
            index = page * 8 + row_index
            top = 40 + row_index * 132
            row = metrics[0]["rows"][index]
            draw.text((4, top), f"p{index:02d}: shape {row['requested']['face_shape']} -> {row['edited_shape']}", fill="black")
            samples = (tensors[0][index * 4], tensors[0][index * 4 + 3],
                       tensors[1][index * 4], tensors[1][index * 4 + 3])
            for column, sample in enumerate(samples):
                sheet.paste(_image(sample), (column * 112 + 4, top + 20))
        sheet.save(output.parent / f"dual-attention-pairs-page{page + 1}.png")


def compare(control_checkpoint: Path, variant_checkpoint: Path, control_metrics: Path,
            variant_metrics: Path, output: Path) -> dict:
    """Reject unequal training configurations or evaluation prompts before comparing."""
    snapshots = [torch.load(path, map_location="cpu", weights_only=True)
                 for path in (control_checkpoint, variant_checkpoint)]
    configs = []
    for saved in snapshots:
        config = dict(saved["config"])
        config["text"] = {key: value for key, value in config["text"].items() if key != "conditioning"}
        configs.append(config)
    if configs[0] != configs[1]:
        raise ValueError("Control and intervention training configurations differ beyond conditioning")
    if [saved["config"]["text"]["conditioning"] for saved in snapshots] != [
            "cross_attention_8x8", "cross_attention_16x16_8x8"]:
        raise ValueError("Expected the 8×8 control and 16×16+8×8 intervention")
    for key in ("step", "examples_seen", "training_images", "validation_images", "sampler"):
        if snapshots[0][key] != snapshots[1][key]:
            raise ValueError(f"Unequal training budget or data: {key}")
    metrics = [json.loads(path.read_text()) for path in (control_metrics, variant_metrics)]
    for saved, measured, checkpoint in zip(snapshots, metrics, (control_checkpoint, variant_checkpoint)):
        if measured["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest():
            raise ValueError("Metrics and checkpoint hashes differ")
        if measured["manifest_sha256"] != saved["config"]["manifest_sha256"]:
            raise ValueError("Metrics and training manifests differ")
    for key in ("attribute_probe_sha256", "probe_manifest_sha256", "manifest_sha256", "selection_seed",
                "generation_seeds", "color_edit", "shape_edit", "real_accuracy"):
        if metrics[0][key] != metrics[1][key]:
            raise ValueError(f"Evaluation protocols differ: {key}")
    fields = ("image", "group", "requested", "edited_color", "edited_shape", "captions")
    selected = [[{key: row[key] for key in fields} for row in result["rows"]] for result in metrics]
    if selected[0] != selected[1]:
        raise ValueError("Evaluation prompt selections or edits differ")
    result = {"step": snapshots[0]["step"], "examples_seen": snapshots[0]["examples_seen"],
              "training_configurations_match_except_conditioning": True,
              "evaluation_prompts_and_protocol_match": True,
              "control": screening_gate(metrics[0]), "intervention": screening_gate(metrics[1]),
              "evaluation_sha256": [hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in (control_metrics, variant_metrics)]}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_comparison_sheets(metrics, (control_metrics, variant_metrics), output)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-checkpoint", type=Path, default=Path("data/runs/conditioning-pilot-attention/checkpoint.pt"))
    parser.add_argument("--variant-checkpoint", type=Path, default=Path("data/runs/conditioning-pilot-dual-attention/checkpoint.pt"))
    parser.add_argument("--control-metrics", type=Path, default=Path("data/runs/dual-attention-control-validation/metrics.json"))
    parser.add_argument("--variant-metrics", type=Path, default=Path("data/runs/dual-attention-variant-validation/metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/dual-attention-comparison.json"))
    args = parser.parse_args()
    compare(args.control_checkpoint, args.variant_checkpoint, args.control_metrics, args.variant_metrics, args.output)


if __name__ == "__main__":
    main()
