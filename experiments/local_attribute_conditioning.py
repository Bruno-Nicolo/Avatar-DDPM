"""Run and evaluate a frozen local comparison of color-only and multi-attribute CE."""

import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F

from avatar_diffusion.attribute_conditioning import ARCHITECTURE, FIELDS, LABELS, CLASS_IDS, SemanticProbe, semantic_targets
from avatar_diffusion.captions import Vocabulary, caption_from_attributes
from avatar_diffusion.data import read_attributes
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.reproducibility import configure, environment, capture_rng, restore_rng
from avatar_diffusion.train import build_parser, train

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "data/runs/local-attribute-conditioning-full-teachers"
PROTOCOL = ROOT / "experiments/results/local-attribute-conditioning-full-teachers-protocol.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def status(stage, **details):
    write_json(RUN / "status.json", {"stage": stage, "pid": os.getpid(), **details})
    print(json.dumps({"stage": stage, **details}), flush=True)


def load_data(protocol):
    vocab = Vocabulary.load(ROOT / protocol["vocabulary"])
    names = json.loads((ROOT / protocol["selection"]).read_text())["images"]
    data = AvatarDataset(ROOT / protocol["manifest"], ROOT / protocol["data_root"], "train", vocabulary=vocab)
    val = AvatarDataset(ROOT / protocol["manifest"], ROOT / protocol["data_root"], "validation", vocabulary=vocab)
    if (len(data) != protocol["classifier_training"]["training_images"] or len(names) != 5000
            or len(set(names)) != 5000 or not set(names) <= set(data.names) or set(data.names) & set(val.names)):
        raise ValueError("Expected full train-only classifier pool, 5000 generator examples and disjoint validation")
    for dataset, field in ((data, "classifier_train_fingerprint"), (val, "validation_fingerprint")):
        if dataset.fingerprint() != protocol[field] or any((ids == 1).any() for ids, _ in dataset.encoded):
            raise ValueError("Dataset or train-only vocabulary changed: " + field)
    return data, val


def targets_for(data):
    return torch.tensor([semantic_targets(read_attributes((data.data_root / name).with_suffix(".csv"))) for name in data.names])


@torch.no_grad()
def measure(model, images, targets, device):
    model.eval()
    predictions = {field: [] for field in FIELDS}
    for batch in images.split(128):
        logits = model(batch.to(device))
        for field in FIELDS:
            predictions[field].append(logits[field].argmax(1).cpu())
    result = {}
    for index, field in enumerate(FIELDS):
        actual = targets[:, index]
        predicted = torch.cat(predictions[field])
        valid = actual >= 0
        recalls = []
        counts = []
        for value in range(len(LABELS[field])):
            selected = actual == value
            counts.append(int(selected.sum()))
            recalls.append(float((predicted[selected] == value).float().mean()) if selected.any() else None)
        present = [value for value in recalls if value is not None]
        result[field] = {"accuracy": float((predicted[valid] == actual[valid]).float().mean()),
                         "macro_recall": sum(present) / len(present), "class_counts": counts, "per_class_recall": recalls}
    return result


def qualify(scores, protocol):
    return {field: scores[field]["accuracy"] >= protocol["teacher_gates"][field]["accuracy"]
            and scores[field]["macro_recall"] >= protocol["teacher_gates"][field]["macro_recall"]
            and all(count > 0 for count in scores[field]["class_counts"]) for field in FIELDS}


@torch.no_grad()
def calibrate_batchnorm(model, images, batch_size):
    """Recompute only BatchNorm statistics on train pixels, with Dropout disabled."""
    model.eval()
    norms = [layer for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)]
    momenta = [layer.momentum for layer in norms]
    for layer in norms:
        layer.reset_running_stats()
        layer.momentum = None
        layer.train()
    for batch in images.split(batch_size):
        model(batch)
    for layer, momentum in zip(norms, momenta):
        layer.momentum = momentum
    model.eval()


def train_probe(role, seed, data, validation, protocol, device):
    """Fit real train images for the declared fixed budget; validation never selects weights."""
    output = RUN / role
    output.mkdir(exist_ok=True)
    settings = protocol["classifier_training"]
    epochs, batch_size = settings["epochs"], settings["batch"]
    config = {"protocol_sha256": digest(PROTOCOL), "seed": seed, "role": role,
              "environment": environment(), "device": str(device), "labels": LABELS,
              "train_fingerprint": protocol["classifier_train_fingerprint"], "epochs": epochs, "architecture": ARCHITECTURE}
    checkpoint = output / "checkpoint.pt"
    configure(seed, 4)
    model = SemanticProbe().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=settings["final_learning_rate"])
    data.cache_images()
    images = data._cached_images.to(device)
    actual = targets_for(data).to(device)
    weights = {}
    for index, field in enumerate(FIELDS):
        # Count only observable labels, rather than assigning bald examples to hair-color zero.
        counts = torch.bincount(actual[:, index][actual[:, index] >= 0].cpu(), minlength=len(LABELS[field])).float()
        if (counts == 0).any():
            raise ValueError("Training selection misses a semantic class: " + field)
        weights[field] = (1 / counts).to(device)
    generator = torch.Generator().manual_seed(seed)
    first, history = 0, []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            raise ValueError("Probe resume provenance differs")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        first, history = saved["epoch"], saved["history"]
        restore_rng(saved["rng"], device, generator)
    for epoch in range(first, epochs):
        model.train()
        order = torch.randperm(len(data), generator=generator)
        total = 0.0
        for indices in order.split(batch_size):
            logits = model(images[indices.to(device)])
            labels = actual[indices.to(device)]
            loss = sum(F.cross_entropy(logits[field], labels[:, index], weight=weights[field], ignore_index=-1)
                       for index, field in enumerate(FIELDS) if (labels[:, index] >= 0).any()) / len(FIELDS)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite semantic classifier loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        history.append({"epoch": epoch + 1, "train_ce": total / len(data), "learning_rate": optimizer.param_groups[0]["lr"]})
        scheduler.step()
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({"config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch + 1, "history": history, "scheduler": scheduler.state_dict(),
                    "rng": capture_rng(device, generator)}, temporary)
        temporary.replace(checkpoint)
        status(role, epoch=epoch + 1, train_ce=history[-1]["train_ce"])
    calibrate_batchnorm(model, images, batch_size)
    train_scores = measure(model, images, actual.cpu(), device)
    validation.cache_images()
    scores = measure(model, validation._cached_images, targets_for(validation), device)
    eligible = qualify(scores, protocol)
    saved = {"model": {k: v.cpu() for k, v in model.state_dict().items()},
             "role": "semantic_training_teacher" if role == "teacher" else "semantic_evaluation_judge",
             "architecture": ARCHITECTURE, "labels": LABELS, "eligible": eligible, "validation": scores, "seed": seed,
             "training_images": data.names, "train_fingerprint": protocol["classifier_train_fingerprint"],
             "manifest_sha256": digest(ROOT / protocol["manifest"]), "protocol_sha256": digest(PROTOCOL)}
    torch.save(saved, output / "probe.pt")
    write_json(output / "metrics.json", {"training": train_scores, "validation": scores,
                                         "eligible": eligible, "history": history})
    return eligible


def train_arm(label, weights, protocol):
    argv = ["--conditional", "--vocab", str(ROOT / protocol["vocabulary"]), "--manifest", str(ROOT / protocol["manifest"]),
            "--data-root", str(ROOT / protocol["data_root"]), "--training-selection", str(ROOT / protocol["selection"]),
            "--validation-images", "128", "--steps", "31300", "--batch-size", "16", "--timesteps", "100",
            "--base-channels", "32", "--learning-rate", "0.0002", "--seed", "42", "--device", "cpu",
            "--threads", "4", "--log-every", "313", "--checkpoint-every", "313", "--eval-every", "3130",
            "--samples", "4", "--cache-images", "--attribute-teacher", str(RUN / "teacher/probe.pt"),
            "--attribute-weights", json.dumps(weights), "--output", str(RUN / label)]
    args = build_parser().parse_args(argv)
    path = RUN / label / "checkpoint.pt"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["step"] == 31300:
            if (saved["examples_seen"] != 500000 or saved["sampler"] != {"epoch": 100, "next_batch": 0}
                    or saved["config"]["attribute_conditioning"]["weights"] != weights):
                raise ValueError("Completed generator differs from declared arm")
            if (saved["config"]["environment"] != environment()
                    or saved["config"]["attribute_conditioning"]["teacher_sha256"] != digest(RUN / "teacher/probe.pt")
                    or saved["config"]["attribute_conditioning"]["source_sha256"] != digest(ROOT / "avatar_diffusion/attribute_conditioning.py")
                    or saved["config"]["train_source_sha256"] != protocol["train_fingerprint"]):
                raise ValueError("Completed arm teacher/data/environment provenance differs")
            for name, sha in saved["config"]["source_sha256"].items():
                if digest(ROOT / "avatar_diffusion" / name) != sha:
                    raise ValueError("Completed generator source changed")
            return
        args.resume = path
    train(args)


def edited_attributes(attributes, field, manifest):
    """Choose a different caption category without changing other metadata or using OOD pairs."""
    from avatar_diffusion.data import ATTRIBUTE_VARIANTS
    edited = dict(attributes)
    old = CLASS_IDS[field][attributes[field]]
    forbidden = {tuple(pair) for pair in manifest["split"]["heldout_pairs"]}
    for offset in range(1, ATTRIBUTE_VARIANTS[field]):
        value = (attributes[field] + offset) % ATTRIBUTE_VARIANTS[field]
        if CLASS_IDS[field][value] == old:
            continue
        edited[field] = value
        if (edited["face_color"], edited["face_shape"]) in forbidden:
            continue
        return edited
    raise ValueError("No permitted counterfactual: " + field)


@torch.no_grad()
def evaluate_semantics(label, protocol, fields, run=RUN):
    """Measure exact-prompt counterfactuals with the independent frozen CPU judge."""
    from avatar_diffusion.sample_conditional import load_model, sample_prompt
    output = run / f"semantics-{label}"
    if output.exists():
        raise ValueError("Do not overwrite existing semantic evaluation evidence")
    output.mkdir()
    saved_judge = torch.load(run / "judge/probe.pt", map_location="cpu", weights_only=True)
    if saved_judge["role"] != "semantic_evaluation_judge":
        raise ValueError("Training teacher cannot judge generator acceptance")
    judge = SemanticProbe().eval()
    judge.load_state_dict(saved_judge["model"])
    model, vocab, saved = load_model(run / label / "checkpoint.pt")
    manifest = json.loads((ROOT / protocol["manifest"]).read_text())
    names = sorted(row["image"] for row in manifest["records"] if row["split"] == "validation")
    names = random.Random(42).sample(names, 16)
    rows, images = [], []
    for name in names:
        original = read_attributes((ROOT / protocol["data_root"] / name).with_suffix(".csv"))
        targets = semantic_targets(original)
        prompt = caption_from_attributes(original)
        originals = [sample_prompt(model, vocab, prompt, seed) for seed in range(8)]
        for seed, image in enumerate(originals):
            before = judge(image[None])
            correct = {field: bool(before[field].argmax(1).item() == targets[FIELDS.index(field)])
                       for field in fields if targets[FIELDS.index(field)] >= 0}
            diversity = float((image - originals[(seed + 1) % 8]).square().mean().sqrt())
            for field in fields:
                if field == "hair_color" and original["hair"] == 0:
                    continue
                edited = edited_attributes(original, field, manifest)
                edit_prompt = caption_from_attributes(edited)
                changed = sample_prompt(model, vocab, edit_prompt, seed)
                after = judge(changed[None])
                actual = semantic_targets(edited)
                prediction = after[field].argmax(1).item()
                if actual[FIELDS.index(field)] < 0:
                    raise ValueError("Requested edit became invisible")
                preserved = {other: bool(after[other].argmax(1).item() == before[other].argmax(1).item())
                             for other in fields if other != field and targets[FIELDS.index(other)] >= 0
                             and actual[FIELDS.index(other)] >= 0}
                rows.append({"image": name, "seed": seed, "field": field, "prompts": [prompt, edit_prompt],
                             "targets": actual, "original_correct": correct, "target_correct": prediction == actual[FIELDS.index(field)],
                             "edit_success": prediction == actual[FIELDS.index(field)] and prediction != before[field].argmax(1).item(),
                             "preserved_predictions": preserved, "seed_rmse": diversity})
                images.append(changed)
        print(f"semantic {label}: {len(rows)} edit cases, completed {name}", flush=True)
    torch.save(torch.stack(images), output / "samples.pt")
    result = {"rows": rows, "judge_sha256": digest(run / "judge/probe.pt"), "checkpoint_sha256": digest(run / label / "checkpoint.pt"),
              "manifest_sha256": digest(ROOT / protocol["manifest"]), "fields": fields,
              "training_steps": saved["step"], "training_examples_seen": saved["examples_seen"], "seed_pairs": "16 prompts x8 seeds",
              "warning": "Preservation of classifier predictions is not a visual preservation verdict."}
    write_json(output / "metrics.json", result)
    return result


def compare_results(fields, run=RUN, caption_policies=None, sampling_metadata=None):
    left, right = [json.loads((run / f"semantics-{label}/metrics.json").read_text()) for label in ("control", "candidate")]
    for field in ("judge_sha256", "manifest_sha256", "fields", "training_steps", "training_examples_seen"):
        if left[field] != right[field]:
            raise ValueError("Semantic evaluation protocols differ")
    paired = [{(row["image"], row["seed"], row["field"]): row for row in report["rows"]} for report in (left, right)]
    if paired[0].keys() != paired[1].keys() or any(len(rows) != len(report["rows"]) for rows, report in zip(paired, (left, right))):
        raise ValueError("Evaluation cases differ or contain duplicates")
    for key in paired[0]:
        if any(paired[0][key][field] != paired[1][key][field] for field in ("prompts", "targets")):
            raise ValueError("Actual paired prompts/targets differ")
    configs = [torch.load(run / label / "checkpoint.pt", map_location="cpu", weights_only=True)["config"] for label in ("control", "candidate")]
    objectives = [config.pop("attribute_conditioning") for config in configs]
    if sampling_metadata is not None:
        if (configs[0].pop('conditioning_sampling', None) is not None
                or configs[1].pop('conditioning_sampling', None) != sampling_metadata
                or configs[0]['loader'].pop('shuffle') != 'seed_plus_epoch'
                or configs[1]['loader'].pop('shuffle') != 'conditioning_cells_with_replacement_seed_plus_cycle'):
            raise ValueError('Unexpected image sampling policy in comparison')
    if caption_policies is not None:
        from avatar_diffusion.training_captions import CAPTION_POLICIES
        if len(caption_policies) != 2:
            raise ValueError('Declare both compared caption policies')
        for config, policy in zip(configs, caption_policies):
            actual = config.pop('training_captions', None)
            expected = None if policy == 'complete' else {
                'policy': CAPTION_POLICIES[policy],
                'source_sha256': digest(ROOT/'avatar_diffusion/training_captions.py'),
                'batches_per_epoch': (config['train_count'] + config['batch_size'] - 1) // config['batch_size']}
            if actual != expected:
                raise ValueError('Unexpected caption policy or source in comparison')
        if objectives[0] != objectives[1]:
            raise ValueError("Caption comparison requires identical semantic supervision")
    if configs[0] != configs[1] or objectives[0]["teacher_sha256"] != objectives[1]["teacher_sha256"]:
        raise ValueError("Training differs beyond the declared objective, captions or sampling policy")
    prompts = sorted({name for name, seed, field in paired[0]})
    draws = np.random.default_rng(42).integers(0, len(prompts), (2000, len(prompts)))
    metrics = {}
    for field in fields:
        arrays = [np.array([np.mean([row["edit_success"] for row in report["rows"] if row["image"] == name and row["field"] == field])
                           for name in prompts if any(row["image"] == name and row["field"] == field for row in report["rows"])]) for report in (left, right)]
        # Missing bald-hair-color cases exclude complete prompt clusters for that head.
        head_draws = np.random.default_rng(42).integers(0, len(arrays[0]), (2000, len(arrays[0])))
        delta = arrays[1] - arrays[0]
        metrics[field] = {"control": float(arrays[0].mean()), "candidate": float(arrays[1].mean()),
                          "delta": float(delta.mean()), "paired95": np.quantile(delta[head_draws].mean(1), [.025, .975]).tolist()}
    subprocess.run([sys.executable, "-m", "experiments.compare_quality", str(run / "quality-control/metrics.json"),
                    str(run / "quality-candidate/metrics.json"), "--output", str(run / "quality-comparison.json")], check=True)
    quality = json.loads((run / "quality-comparison.json").read_text())
    auxiliary = {}
    for metric in ("preservation", "seed_diversity", "original_accuracy"):
        values = []
        for report in (left, right):
            by_prompt = []
            for name in prompts:
                group = [row for row in report["rows"] if row["image"] == name]
                if metric == "preservation":
                    samples = [value for row in group for value in row["preserved_predictions"].values()]
                elif metric == "seed_diversity":
                    samples = [row["seed_rmse"] for row in group]
                else:
                    samples = [value for row in group for value in row["original_correct"].values()]
                by_prompt.append(np.mean(samples))
            values.append(np.array(by_prompt))
        delta = values[1] - values[0]
        auxiliary[metric] = {"control": float(values[0].mean()), "candidate": float(values[1].mean()),
                             "delta": float(delta.mean()), "paired95": np.quantile(delta[draws].mean(1), [.025, .975]).tolist()}
    noncolor = [field for field in fields if field != "face_color"]
    mean_delta = np.mean([metrics[field]["delta"] for field in noncolor])
    gates = {"noncolor_mean_point_gain_at_least_10pp": bool(mean_delta >= .10),
             "two_noncolor_heads_improve_confidently": sum(metrics[f]["paired95"][0] > 0 for f in noncolor) >= 2,
             "color_noninferiority_5pp": metrics["face_color"]["paired95"][0] >= -.05,
             "quality_degradation_within_accepted_0.02": quality["paired_95_interval"][1] <= .02,
             "preservation_within_10pp": auxiliary["preservation"]["paired95"][0] >= -.10,
             "seed_diversity_retained": auxiliary["seed_diversity"]["candidate"] >= .8 * auxiliary["seed_diversity"]["control"]}
    result = {"attribute_edit_success": metrics, "auxiliary": auxiliary, "quality": quality, "gates": gates, "numeric_pass": all(gates.values()),
              "visual_short_prompt_and_preservation_review": "pending", "promotion": False,
              "warning": "Single training seed; shared classifier family; apparent gains require visual corroboration."}
    write_json(run / "comparison.json", result)
    return result


@torch.no_grad()
def short_panel(run=RUN):
    """Save the historical exact 32 short requests for later visual review."""
    from PIL import Image, ImageDraw
    from avatar_diffusion.sample_conditional import load_model, sample_prompt
    protocol = json.loads((ROOT / "experiments/results/color-conditioning-protocol.json").read_text())["short_panel"]
    requests = [{"prompt": request["prompt"], "requested": request["requested"], "seed": seed}
                for request in protocol["requests"] for seed in protocol["seeds"]]
    columns = ["control", "candidate"]
    random.Random(2026).shuffle(columns)
    pixels = []
    for label in columns:
        model, vocab, _ = load_model(run / label / "checkpoint.pt")
        pixels.append(torch.stack([sample_prompt(model, vocab, row["prompt"], row["seed"]) for row in requests]))
    torch.save(torch.stack(pixels), run / "short-samples.pt")
    grid = Image.new("RGB", (224, 32 * 100 + 28), "white")
    draw = ImageDraw.Draw(grid)
    draw.text((10, 5), "A                   B", fill="black")
    for column, samples in enumerate(pixels):
        for index, sample in enumerate(samples):
            image = ((sample.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
            grid.paste(Image.fromarray(image).resize((96, 96), Image.Resampling.NEAREST), (column * 112, 28 + index * 100))
    grid.save(run / "short-panel.png")
    write_json(run / "short-requests.json", requests)
    write_json(run / "short-column-key.json", columns)


def verify_sources(protocol):
    for name, sha in protocol["sha256"].items():
        if digest(ROOT / name) != sha:
            raise ValueError("Frozen source/input changed: " + name)


def main():
    os.chdir(ROOT)
    RUN.mkdir(parents=True, exist_ok=True)
    try:
        protocol = json.loads(PROTOCOL.read_text())
        verify_sources(protocol)
        configure(42, 4)
        device = torch.device("cpu")
        runtime = {"environment": environment(), "device": "cpu", "protocol_sha256": digest(PROTOCOL)}
        path = RUN / "runtime.json"
        if path.exists() and json.loads(path.read_text()) != runtime:
            raise ValueError("Local environment/protocol changed; exact resume refused")
        write_json(path, runtime)
        status("preflight")
        data, validation = load_data(protocol)
        teacher = train_probe("teacher", 314159, data, validation, protocol, device)
        verify_sources(protocol)
        for dataset, key in ((data, "classifier_train_fingerprint"), (validation, "validation_fingerprint")):
            if dataset.fingerprint() != protocol[key]:
                raise ValueError("Raw images or labels changed between classifier stages: " + key)
        judge = train_probe("judge", 271828, data, validation, protocol, device)
        fields = [field for field in FIELDS if teacher[field] and judge[field]]
        write_json(RUN / "eligibility.json", {"teacher": teacher, "judge": judge, "supervised_and_evaluated": fields})
        if len(fields) != len(FIELDS):
            status("qualification_failed", eligible=fields,
                   reason="All six attributes must qualify in teacher and judge; no thresholds weakened")
            return
        del data, validation
        for label, weights in (("control", {"face_color": .01}), ("candidate", {field: .01 for field in fields})):
            status(label + "_training", supervised=weights)
            verify_sources(protocol)
            train_arm(label, weights, protocol)
        configure(42, 4)
        for label in ("control", "candidate"):
            verify_sources(protocol)
            status(label + "_semantic_evaluation")
            evaluate_semantics(label, protocol, fields)
            status(label + "_quality_evaluation")
            subprocess.run([sys.executable, "-m", "avatar_diffusion.evaluate_quality", "--checkpoint", str(RUN / label / "checkpoint.pt"),
                            "--manifest", protocol["manifest"], "--data-root", protocol["data_root"],
                            "--inception-weights", protocol["inception_weights"], "--count", "512", "--output", str(RUN / f"quality-{label}")], check=True)
        status("short_prompt_panel")
        short_panel()
        result = compare_results(fields)
        status("numeric_evaluation_complete", numeric_pass=result["numeric_pass"], visual_review="pending", demo_changed=False)
    except BaseException as error:
        status("failed", error=str(error))
        raise


if __name__ == "__main__":
    main()
