"""Matched Colab color-loss experiment; frozen teacher and independent evaluation judge."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from avatar_diffusion.attribute_probe import AttributeProbe, accuracy
from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.data import read_attributes
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.reproducibility import configure, environment
from avatar_diffusion.train import build_parser, train

PROTOCOL = Path("experiments/results/color-conditioning-protocol.json")
RUN = Path("/content/drive/MyDrive/avatar-diffusion/color-conditioning-5000")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_inputs():
    protocol = json.loads(PROTOCOL.read_text())
    for name, expected in protocol["sha256"].items():
        if digest(name) != expected:
            raise ValueError("Frozen input changed: " + name)
    vocab = Vocabulary.load(Path(protocol["vocabulary"]))
    names = json.loads(Path(protocol["selection"]).read_text())["images"]
    data = AvatarDataset(Path(protocol["manifest"]), Path(protocol["data_root"]), "train", vocabulary=vocab, selection=names)
    validation = AvatarDataset(Path(protocol["manifest"]), Path(protocol["data_root"]), "validation", 128, vocab)
    if len(data) != 5000 or set(data.names) & set(validation.names):
        raise ValueError("Invalid train/validation selection")
    for dataset, field in ((data, "train_fingerprint"), (validation, "validation_fingerprint")):
        if dataset.fingerprint() != protocol[field] or any((ids == 1).any() for ids, _ in dataset.encoded):
            raise ValueError("Dataset/vocabulary changed: " + field)
    return protocol, data


def train_teacher(protocol, data):
    """Fit only color on the 5,000 real training images; fixed final epoch, separate seed."""
    path = RUN / "teacher.pt"
    if path.exists():
        saved = torch.load(path, weights_only=True)
        if saved["protocol_sha256"] != digest(PROTOCOL) or saved["training_images"] != data.names:
            raise ValueError("Teacher provenance differs")
        return path
    configure(314159, 4)
    images = torch.stack([data[index][0] for index in range(len(data))])
    labels = torch.tensor([[read_attributes((data.data_root / name).with_suffix(".csv"))["face_color"], 0]
                           for name in data.names])
    model = AttributeProbe()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    history = []
    for epoch in range(10):
        model.train()
        order = torch.randperm(len(images), generator=torch.Generator().manual_seed(314159 + epoch))
        total = 0.0
        for indices in order.split(128):
            color, _ = model(images[indices])
            loss = F.cross_entropy(color, labels[indices, 0])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        history.append({"epoch": epoch + 1, "color_ce": total / len(images)})
        print("teacher", history[-1], flush=True)
    # Validation checks teacher eligibility, never fits weights or selects an epoch.
    validation = AvatarDataset(Path(protocol["manifest"]), Path(protocol["data_root"]), "validation")
    val_images = torch.stack([validation[index] for index in range(len(validation))])
    val_labels = torch.tensor([[read_attributes((validation.data_root / name).with_suffix(".csv"))["face_color"], 0]
                               for name in validation.names])
    score = accuracy(model, val_images, val_labels)["face_color_accuracy"]
    saved = {"model": model.state_dict(), "role": "color_training_teacher", "activation": "gelu",
             "validation_color_accuracy": score, "seed": 314159, "epochs": 10,
             "training_images": data.names, "protocol_sha256": digest(PROTOCOL), "environment": environment()}
    torch.save(saved, path)
    (RUN / "teacher-history.json").write_text(json.dumps({"history": history, "validation_color_accuracy": score}, indent=2))
    if score < .90:
        raise ValueError(f"Teacher accuracy {score:.3f} below 90%; experiment stopped without tuning on validation")
    return path


def train_arm(label, protocol, teacher):
    """Train each arm from the identical seed, or resume its exact compatible cursor."""
    output = RUN / label
    argv = ["--conditional", "--vocab", protocol["vocabulary"], "--manifest", protocol["manifest"],
            "--data-root", protocol["data_root"], "--training-selection", protocol["selection"],
            "--validation-images", "128", "--steps", "31300", "--batch-size", "16", "--timesteps", "100",
            "--base-channels", "32", "--learning-rate", "0.0002", "--seed", "42", "--device", "cuda",
            "--threads", "4", "--log-every", "313", "--checkpoint-every", "313", "--eval-every", "3130",
            "--samples", "4", "--output", str(output)]
    if label == "candidate":
        argv += ["--color-teacher", str(teacher), "--color-weight", "0.01"]
    args = build_parser().parse_args(argv)
    checkpoint = output / "checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["step"] == 31300:
            if saved["examples_seen"] != 500000 or saved["sampler"] != {"epoch": 100, "next_batch": 0}:
                raise ValueError("Completed arm has wrong training budget")
            if saved["config"]["environment"] != environment() or saved["training_images"] != sorted(json.loads(Path(protocol["selection"]).read_text())["images"]):
                raise ValueError("Completed arm provenance differs")
            for name, sha in saved["config"]["source_sha256"].items():
                if sha != digest(Path("avatar_diffusion") / name):
                    raise ValueError("Completed arm source differs")
            if label == "candidate" and saved["config"]["color_conditioning"]["teacher_sha256"] != digest(teacher):
                raise ValueError("Completed arm teacher differs")
            return
        args.resume = checkpoint
    train(args)


def compare_results():
    """Bootstrap paired prompts using a judge that never supplies training gradients."""
    subprocess.run([sys.executable, "-m", "experiments.compare_quality", str(RUN / "quality-control/metrics.json"),
                    str(RUN / "quality-candidate/metrics.json"), "--output", str(RUN / "quality-comparison.json")], check=True)
    reports = [json.loads((RUN / f"conditioning-{label}/metrics.json").read_text()) for label in ("control", "candidate")]
    for field in ("manifest_sha256", "attribute_probe_sha256", "generation_seeds", "split", "evaluator_sha256", "training_steps", "training_examples_seen"):
        if reports[0][field] != reports[1][field]:
            raise ValueError("Evaluation protocols differ: " + field)
    rows = [{(r["image"], r["seed"]): r for r in report["rows"]} for report in reports]
    if rows[0].keys() != rows[1].keys() or any(len(row) != len(report["rows"]) for row, report in zip(rows, reports)):
        raise ValueError("Unpaired or duplicate cases")
    for key in rows[0]:
        for field in ("captions", "requested", "edited_color", "edited_shape", "next_seed"):
            if rows[0][key][field] != rows[1][key][field]:
                raise ValueError("Paired request differs")
    configs = [torch.load(RUN / label / "checkpoint.pt", map_location="cpu", weights_only=True)["config"] for label in ("control", "candidate")]
    treatment = configs[1].pop("color_conditioning")
    if configs[0] != configs[1] or treatment["weight"] != .01:
        raise ValueError("Training changed beyond declared objective")
    prompts = sorted({name for name, seed in rows[0]})
    draws = np.random.default_rng(42).integers(0, len(prompts), (2000, len(prompts)))
    metrics = {}
    for field in ("color_edit_success", "original_color_correct", "color_edit_preserves_shape", "shape_edit_preserves_color", "seed_change_rmse"):
        values = [np.array([np.mean([r[field] for (name, seed), r in row.items() if name == prompt]) for prompt in prompts]) for row in rows]
        delta = values[1] - values[0]
        metrics[field] = {"control": float(values[0].mean()), "candidate": float(values[1].mean()),
                          "delta": float(delta.mean()), "paired_95_interval": np.quantile(delta[draws].mean(1), [.025, .975]).tolist()}
    quality = json.loads((RUN / "quality-comparison.json").read_text())
    gates = {"color_improvement": metrics["color_edit_success"]["delta"] >= .05 and metrics["color_edit_success"]["paired_95_interval"][0] > 0,
             "original_color_preserved": metrics["original_color_correct"]["paired_95_interval"][0] >= -.05,
             "preservation": all(metrics[f]["paired_95_interval"][0] >= -.05 for f in ("color_edit_preserves_shape", "shape_edit_preserves_color")),
             "diversity": metrics["seed_change_rmse"]["candidate"] >= .8 * metrics["seed_change_rmse"]["control"],
             "quality": quality["paired_95_interval"][1] <= .01}
    result = {"metrics": metrics, "quality": quality, "gates": gates, "numeric_pass": all(gates.values()),
              "visual_short_prompt_and_preservation_review": "pending", "promotion": False,
              "limitation": "Single training seed; classifier proxy can be exploited; shape judge accuracy 63.26%."}
    (RUN / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def main():
    protocol, data = verify_inputs()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    configure(42, 4)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = {"environment": environment(), "gpu": torch.cuda.get_device_name(0),
               "capability": list(torch.cuda.get_device_capability(0)), "cuda": torch.version.cuda,
               "cudnn": torch.backends.cudnn.version(), "protocol_sha256": digest(PROTOCOL)}
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / "runtime.json"
    if path.exists() and json.loads(path.read_text()) != runtime:
        raise ValueError("Runtime/protocol changed; exact resume refused")
    path.write_text(json.dumps(runtime, indent=2))
    teacher = train_teacher(protocol, data)
    for label in ("control", "candidate"):
        print("START", label, flush=True)
        train_arm(label, protocol, teacher)
    # Fixed final checkpoints; evaluations run on CPU, preserving the existing measurement path.
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "torch-fidelity==0.4.0"], check=True)
    for label in ("control", "candidate"):
        for kind, module, extra in (("quality", "evaluate_quality", ["--inception-weights", "inputs/inception.pth", "--count", "512"]),
                                    ("conditioning", "evaluate_conditioning", ["--probe", "inputs/probe-gelu.pt", "--split", "validation", "--ordinary", "16"])):
            output = RUN / f"{kind}-{label}"
            if output.exists():
                raise ValueError("Existing evaluation evidence will not be overwritten: " + str(output))
            subprocess.run([sys.executable, "-m", "avatar_diffusion." + module, "--checkpoint", str(RUN / label / "checkpoint.pt"),
                            "--manifest", protocol["manifest"], "--data-root", protocol["data_root"], "--output", str(output), *extra], check=True)
    compare_results()


if __name__ == "__main__":
    main()
