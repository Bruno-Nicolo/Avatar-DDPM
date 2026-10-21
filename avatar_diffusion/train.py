"""Train the unconditional or text-conditioned 32×32 DDPM on the saved train/validation splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from avatar_diffusion.dataset import AvatarDataset, EpochBatchSampler
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.conditional_unet import ConditionalUNet
from avatar_diffusion.reproducibility import configure, environment, capture_rng, restore_rng
from avatar_diffusion.training_metrics import memory_usage, sample_grid, validation_loss, prepare_batch


CHECKPOINT_VERSION = 3


def validate_training_options(args: argparse.Namespace) -> dict:
    """Check combinations of supervision, caption policies and initialization."""
    if not math.isfinite(args.color_weight) or args.color_weight < 0:
        raise ValueError("color-weight must be finite and nonnegative")
    if bool(args.color_teacher) != (args.color_weight > 0) or (args.color_teacher and not args.conditional):
        raise ValueError("Color supervision requires conditional training, a teacher and positive weight")
    attribute_weights = json.loads(args.attribute_weights)
    if not isinstance(attribute_weights, dict):
        raise ValueError("attribute-weights must be a JSON object")
    if args.attribute_teacher and (args.color_teacher or not args.conditional or not attribute_weights):
        raise ValueError("Semantic supervision requires conditional training, weights and no color-only teacher")
    if attribute_weights and not args.attribute_teacher:
        raise ValueError("Attribute weights require a semantic teacher")
    if args.balance_conditioning_sampling and not args.attribute_teacher:
        raise ValueError('Conditioning-cell sampling requires the qualified semantic teacher and labels')
    if (not math.isfinite(args.attribute_alpha_floor) or not 0 <= args.attribute_alpha_floor <= 1
            or (args.attribute_alpha_floor > 0 and not args.attribute_teacher)):
        raise ValueError("Semantic alpha floor must be finite in [0,1] and requires an attribute teacher")
    if args.training_captions != "complete" and not args.attribute_teacher:
        raise ValueError("Partial semantic captions require the qualified attribute teacher")
    if bool(args.initialize_from) != bool(args.initialize_sha256):
        raise ValueError("Initialization requires both a parent checkpoint and its declared SHA256")
    return attribute_weights


def load_training_data(args: argparse.Namespace):
    """Load train/validation datasets and the optional training vocabulary."""
    vocabulary = Vocabulary.load(args.vocab) if args.conditional else None
    selection = json.loads(args.training_selection.read_text())["images"] if args.training_selection else None
    train_data = AvatarDataset(args.manifest, args.data_root, "train", args.images, vocabulary, selection)
    validation_data = AvatarDataset(args.manifest, args.data_root, "validation", args.validation_images, vocabulary)
    if args.cache_images:
        train_data.cache_images()
        validation_data.cache_images()
    if set(train_data.names) & set(validation_data.names):
        raise ValueError("Train and validation splits overlap")
    return vocabulary, train_data, validation_data


def training_config(args, device, vocabulary, train_data, validation_data) -> dict:
    """Record architecture, data identities and source hashes for exact resume."""
    config = {
        "architecture": "gelu_course",
        "base_channels": args.base_channels, "timesteps": args.timesteps,
        "schedule": "linear_1000_scaled", "image_size": 32, "coordinate_channels": True,
        "batch_size": args.batch_size, "seed": args.seed,
        "optimizer": {"name": "AdamW", "lr": args.learning_rate, "betas": [0.9, 0.999],
                      "eps": 1e-8, "weight_decay": 0.01},
        "device": str(device), "environment": environment(),
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("train.py", "ddpm.py", "conditional_unet.py", "text_encoder.py",
                         "dataset.py", "data.py", "captions.py", "attribute_labels.py",
                         "reproducibility.py", "training_metrics.py", "training_sampling.py")
        },
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "train_source_sha256": train_data.fingerprint(),
        "validation_source_sha256": validation_data.fingerprint(),
        "preprocessing": train_data.preprocessing,
        "train_count": len(train_data), "validation_count": len(validation_data),
        "validation_seed": args.seed + 10_000,
        "sample_seeds": list(range(args.seed + 20_000, args.seed + 20_000 + args.samples)),
        "loader": {"workers": 0, "shuffle": "seed_plus_epoch", "drop_last": False, "cache_images": args.cache_images},
    }
    if args.training_captions != "complete":
        from avatar_diffusion.training_captions import CAPTION_POLICIES
        config["training_captions"] = {"policy": CAPTION_POLICIES[args.training_captions],
            "batches_per_epoch": math.ceil(len(train_data) / args.batch_size),
            "source_sha256": hashlib.sha256((Path(__file__).parent / "training_captions.py").read_bytes()).hexdigest()}
    if vocabulary is not None:
        config["text"] = {"tokens": list(vocabulary.tokens), "max_length": vocabulary.max_length,
                          "width": 64, "layers": 2, "heads": 4, "conditioning": "cross_attention_8x8"}
    return config


def prepare_color_teacher(args, device, train_data, config):
    """Load color supervision and its targets without consuming the training RNG."""
    rng_before_teacher = capture_rng(device, torch.Generator().manual_seed(args.seed))
    from avatar_diffusion.color_conditioning import load_teacher
    teacher = load_teacher(args.color_teacher, device)
    config["color_conditioning"] = {
        "teacher_sha256": hashlib.sha256(args.color_teacher.read_bytes()).hexdigest(),
        "weight": args.color_weight, "objective": "mean(alpha_bar_t * CE(teacher(clamp(x0_hat)), face_color))",
        "source_sha256": hashlib.sha256((Path(__file__).parent / "color_conditioning.py").read_bytes()).hexdigest(),
        "probe_source_sha256": hashlib.sha256((Path(__file__).parent / "attribute_probe.py").read_bytes()).hexdigest(),
    }
    from avatar_diffusion.data import read_attributes
    color_targets = {}
    for name, (ids, valid) in zip(train_data.names, train_data.encoded):
        key = tuple(ids.tolist())
        target = read_attributes((args.data_root / name).with_suffix(".csv"))["face_color"]
        if key in color_targets and color_targets[key] != target:
            raise ValueError("Identical encoded captions have conflicting color targets")
        color_targets[key] = target
    # Loading an independent teacher must not alter the generator initialization or dropout RNG.
    restore_rng(rng_before_teacher, device, torch.Generator().manual_seed(args.seed))
    return teacher, color_targets


def prepare_semantic_teacher(args, device, vocabulary, train_data, config, attribute_weights):
    """Verify semantic supervision and record its provenance in the run config."""
    from avatar_diffusion.attribute_conditioning import load_teacher as load_semantic_teacher, semantic_targets, COARSE_LABELS
    from avatar_diffusion.data import read_attributes
    rng_before_teacher = capture_rng(device, torch.Generator().manual_seed(args.seed))
    semantic_teacher, teacher_saved = load_semantic_teacher(args.attribute_teacher, device, attribute_weights)
    teacher_data = AvatarDataset(args.manifest, args.data_root, "train", vocabulary=vocabulary)
    teacher_fingerprint = teacher_data.fingerprint()
    if (teacher_saved["training_images"] != teacher_data.names or
            teacher_saved["manifest_sha256"] != config["manifest_sha256"] or
            teacher_saved["train_fingerprint"] != teacher_fingerprint):
        raise ValueError("Semantic teacher uses different training data or metadata")
    config["attribute_conditioning"] = {
        "teacher_sha256": hashlib.sha256(args.attribute_teacher.read_bytes()).hexdigest(),
        "weights": attribute_weights, "alpha_floor": args.attribute_alpha_floor,
        "objective": "sum(lambda_a * mean(max(alpha_bar_t, floor) * CE_a)); fine or coarse visible constraints; omitted targets ignored",
        "coarse_labels": {field: list(labels) for field, labels in COARSE_LABELS.items()},
        "teacher_training_policy": "complete manifest train split; validation and test excluded",
        "teacher_training_images": len(teacher_data), "teacher_train_source_sha256": teacher_fingerprint,
        "source_sha256": hashlib.sha256((Path(__file__).parent / "attribute_conditioning.py").read_bytes()).hexdigest(),
    }
    attribute_targets = {}
    attributes_by_ids = {}
    for name, (ids, valid) in zip(train_data.names, train_data.encoded):
        key = tuple(ids.tolist())
        attributes = read_attributes((args.data_root / name).with_suffix(".csv"))
        target = semantic_targets(attributes)
        if key in attribute_targets and attribute_targets[key] != target:
            raise ValueError("Identical captions have conflicting semantic targets")
        attribute_targets[key] = target
        attributes_by_ids[key] = attributes
    restore_rng(rng_before_teacher, device, torch.Generator().manual_seed(args.seed))
    return semantic_teacher, attribute_targets, attributes_by_ids


def train(args: argparse.Namespace) -> dict:
    """Train in shuffled epochs with fixed validation, samples, and resumable cursors."""
    attribute_weights = validate_training_options(args)
    configure(args.seed, args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    vocabulary, train_data, validation_data = load_training_data(args)
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config = training_config(args, device, vocabulary, train_data, validation_data)
    if vocabulary is not None:
        denoiser = ConditionalUNet(len(vocabulary.tokens), vocabulary.max_length, args.base_channels)
    else:
        denoiser = UNet(args.base_channels)
    model = DDPM(denoiser, args.timesteps).to(device)
    if any(isinstance(layer, torch.nn.SiLU) for layer in model.modules()):
        raise ValueError("New training requires GELU; reproduce SiLU experiments at the frozen historical revision")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    if args.initialize_from:
        from avatar_diffusion.initialization import initialize_model
        config["initialization"] = initialize_model(model, args.initialize_from, args.initialize_sha256,
                                                    config, train_data.names, validation_data.names)
        config["initialization"]["source_sha256"] = hashlib.sha256(
            (Path(__file__).parent / "initialization.py").read_bytes()).hexdigest()
    initial_state = hashlib.sha256()
    for name, value in model.state_dict().items():
        initial_state.update(name.encode() + value.detach().cpu().contiguous().numpy().tobytes())
    config["initial_model_sha256"] = initial_state.hexdigest()
    teacher = None
    if args.color_teacher:
        teacher, color_targets = prepare_color_teacher(args, device, train_data, config)
    semantic_teacher = None
    if args.attribute_teacher:
        semantic_teacher, attribute_targets, attributes_by_ids = prepare_semantic_teacher(
            args, device, vocabulary, train_data, config, attribute_weights)
    sampling_weights = None
    if args.balance_conditioning_sampling:
        from avatar_diffusion.training_sampling import conditioning_sampling_weights
        selected_targets = torch.tensor([attribute_targets[tuple(ids.tolist())] for ids, _ in train_data.encoded])
        sampling_weights, config['conditioning_sampling'] = conditioning_sampling_weights(selected_targets)
        config['loader']['shuffle'] = 'conditioning_cells_with_replacement_seed_plus_cycle'
    training_generator = torch.Generator().manual_seed(args.seed)
    if sampling_weights is None:
        sampler = EpochBatchSampler(len(train_data), args.batch_size, args.seed)
    else:
        from avatar_diffusion.training_sampling import CellBalancedBatchSampler
        sampler = CellBalancedBatchSampler(len(train_data), args.batch_size, args.seed, sampling_weights)
    loader = DataLoader(train_data, batch_sampler=sampler, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    step, examples_seen, training_seconds = 0, 0, 0.0
    loss_history, batch_sizes, logs, validations = [], [], [], []
    best_validation = float("inf")
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved.get("format_version") != CHECKPOINT_VERSION:
            raise ValueError("Resume requires checkpoint format 3 with the epoch sampler cursor")
        if (saved["config"] != config or saved["training_images"] != train_data.names
                or saved["validation_images"] != validation_data.names):
            raise ValueError("Resume configuration, environment, or training data differs from the checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        sampler.load_state_dict(saved["sampler"])
        step, examples_seen, training_seconds = saved["step"], saved["examples_seen"], saved["training_seconds"]
        loss_history, batch_sizes = saved["loss_history"], saved["batch_sizes"]
        logs, validations = saved["logs"], saved["validations"]
        best_validation = saved["best_validation"]
        if args.steps <= step:
            raise ValueError("steps must exceed the checkpoint step")
        # Restore RNGs last: constructing the model already consumed random numbers.
        restore_rng(saved["rng"], device, training_generator)
    elif (args.output / "checkpoint.pt").exists():
        raise ValueError("Output already has a checkpoint; use --resume or a new output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "samples").mkdir(exist_ok=True)
    (args.output / "config.json").write_text(json.dumps({"config": config, "arguments": arguments}, indent=2) + "\n")

    if vocabulary is not None:
        (args.output / "sample-prompts.json").write_text(json.dumps([
            {"seed": seed, "image": validation_data.names[i % len(validation_data)],
             "caption": validation_data.captions[i % len(validation_data)]}
            for i, seed in enumerate(config["sample_seeds"])
        ], indent=2) + "\n")

    def save_checkpoint(path: Path) -> None:
        snapshot = {
            "format_version": CHECKPOINT_VERSION, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "config": config, "arguments": arguments, "step": step,
            "training_images": train_data.names, "validation_images": validation_data.names,
            "sampler": sampler.state_dict(), "rng": capture_rng(device, training_generator),
            "loss_history": loss_history, "batch_sizes": batch_sizes, "logs": logs,
            "validations": validations, "best_validation": best_validation,
            "examples_seen": examples_seen, "training_seconds": training_seconds,
        }
        temporary = path.with_suffix(".tmp")
        torch.save(snapshot, temporary)
        temporary.replace(path)

    def evaluate() -> None:
        nonlocal best_validation
        started = time.perf_counter()
        loss = validation_loss(model, validation_data, args.batch_size, config["validation_seed"], device)
        validation_seconds = time.perf_counter() - started
        sampling_seconds = sample_grid(model, config["sample_seeds"], device,
                                       args.output / "samples" / f"step-{step:06d}.png", validation_data.encoded)
        validations.append({"step": step, "mse": loss, "validation_seconds": validation_seconds,
                            "sampling_seconds": sampling_seconds, **memory_usage(device)})
        print(f"validation step={step} mse={loss:.6f} seconds={validation_seconds:.2f}", flush=True)
        if loss < best_validation:
            best_validation = loss
            save_checkpoint(args.output / "best.pt")

    def save_history() -> None:
        (args.output / "history.json").write_text(json.dumps({
            "loss_history": loss_history, "batch_sizes": batch_sizes, "logs": logs, "validations": validations,
        }, indent=2) + "\n")

    # Validation uses fixed noise and seeds, independent of the training RNG.
    model.train()
    if step == 0:
        evaluate()
        save_checkpoint(args.output / "checkpoint.pt")
        save_history()
    iterator = iter(loader)
    data_window, update_window, images_window = 0.0, 0.0, 0
    max_gradient_norm = 0.0
    loss_window, mse_window, color_window = 0.0, 0.0, 0.0
    attribute_windows = dict.fromkeys(attribute_weights, 0.0)
    # Keep the update budget and epoch cursor explicit, including partial epochs.
    while step < args.steps:
        started = time.perf_counter()
        try:
            clean = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            clean = next(iterator)
        data_seconds = time.perf_counter() - started
        started = time.perf_counter()
        targets = None
        coarse = None
        if teacher is not None:
            targets = torch.tensor([color_targets[tuple(ids.tolist())] for ids in clean[1]], device=device)
        if semantic_teacher is not None:
            targets = torch.tensor([attribute_targets[tuple(ids.tolist())] for ids in clean[1]], device=device)
            if args.training_captions != "complete":
                from avatar_diffusion.training_captions import augment_batch
                clean, targets, coarse = augment_batch(clean, vocabulary, attributes_by_ids, args.seed, step,
                    policy=args.training_captions,
                    batches_per_epoch=config['training_captions']['batches_per_epoch'])
                targets = targets.to(device)
                coarse = {field: values.to(device) for field, values in coarse.items()}
        clean, context = prepare_batch(model, clean, device)
        timesteps = torch.randint(args.timesteps, (len(clean),), generator=training_generator).to(device)
        noise = torch.randn(clean.shape, generator=training_generator).to(device)
        components = {}
        if semantic_teacher is not None:
            from avatar_diffusion.attribute_conditioning import conditioning_loss as semantic_loss
            mse, components = semantic_loss(model, semantic_teacher, clean, timesteps, noise, context, targets,
                                            attribute_weights, coarse, args.attribute_alpha_floor)
            color_loss = mse.new_zeros(())
        elif teacher is None:
            mse = model.loss(clean, timesteps, noise, context)
            color_loss = mse.new_zeros(())
        else:
            from avatar_diffusion.color_conditioning import conditioning_loss
            mse, color_loss = conditioning_loss(model, teacher, clean, timesteps, noise, context, targets)
        loss = mse + args.color_weight * color_loss + sum(attribute_weights[field] * value for field, value in components.items())
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite training loss at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # An infinite threshold measures the gradient norm without clipping updates.
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True).item()
        optimizer.step()
        loss_history.append(loss.item())
        batch_sizes.append(len(clean))
        update_seconds = time.perf_counter() - started
        sampler.advance()
        step += 1
        examples_seen += len(clean)
        training_seconds += data_seconds + update_seconds
        data_window += data_seconds
        update_window += update_seconds
        images_window += len(clean)
        loss_window += loss_history[-1] * len(clean)
        mse_window += mse.item() * len(clean)
        color_window += color_loss.item() * len(clean)
        for field, value in components.items():
            attribute_windows[field] += value.item() * len(clean)
        max_gradient_norm = max(max_gradient_norm, gradient_norm)
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "train_mse": mse_window / images_window,
                   "train_loss": loss_window / images_window, "color_ce_alpha_weighted": color_window / images_window, "examples_seen": examples_seen,
                   "epochs_seen": examples_seen / len(train_data), "data_seconds": data_window,
                   "update_seconds": update_window, "images_per_second": images_window / (data_window + update_window),
                   "max_gradient_norm": max_gradient_norm, **memory_usage(device)}
            if attribute_weights:
                row["attribute_ce_alpha_weighted"] = {field: value / images_window for field, value in attribute_windows.items()}
                attribute_windows = dict.fromkeys(attribute_weights, 0.0)
            logs.append(row)
            print(json.dumps(row), flush=True)
            data_window, update_window, images_window, max_gradient_norm = 0.0, 0.0, 0, 0.0
            loss_window, mse_window, color_window = 0.0, 0.0, 0.0
        evaluated = step % args.eval_every == 0 or step == args.steps
        if evaluated:
            evaluate()
        if evaluated or step % args.checkpoint_every == 0:
            save_checkpoint(args.output / "checkpoint.pt")
            save_history()

    result = {
        "device": str(device), "steps": step, "parameters": sum(p.numel() for p in model.parameters()),
        "train_images": len(train_data), "validation_images": len(validation_data),
        "examples_seen": examples_seen, "epochs_seen": examples_seen / len(train_data),
        "sampling_with_replacement": sampling_weights is not None,
        "initial_validation_mse": validations[0]["mse"], "final_validation_mse": validations[-1]["mse"],
        "best_validation_mse": best_validation, "training_seconds": training_seconds,
        "training_images_per_second": examples_seen / training_seconds,
        "validation_seconds": sum(row["validation_seconds"] for row in validations),
        "sampling_seconds": sum(row["sampling_seconds"] for row in validations),
        **memory_usage(device),
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attribute-teacher", type=Path)
    parser.add_argument("--attribute-weights", default="{}", help="JSON mapping qualified semantic heads to CE weights")
    parser.add_argument("--attribute-alpha-floor", type=float, default=0., help="Minimum timestep weight for semantic image CE")
    parser.add_argument('--balance-conditioning-sampling', action='store_true',
                        help='Draw equally from observed shape/hair/beard-presence cells, with replacement')
    parser.add_argument("--training-captions", choices=("complete", "partial", "covered", "practical"), default="complete")
    parser.add_argument("--initialize-from", type=Path, help="New phase from verified weights; fresh optimizer and cursors")
    parser.add_argument("--initialize-sha256", help="Required expected SHA256 of the initialization parent")
    parser.add_argument("--cache-images", action="store_true", help="Cache normalized 32x32 pixels in RAM")
    parser.add_argument("--color-teacher", type=Path, help="Frozen training-only color classifier")
    parser.add_argument("--color-weight", type=float, default=0.0)
    parser.add_argument("--conditional", action="store_true", help="Train text encoder and cross-attention from scratch")
    parser.add_argument("--vocab", type=Path, default=Path("data/prepared/vocab.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/unconditional-baseline"))
    parser.add_argument("--images", type=int, help="Optional training subset size; default: all training images")
    parser.add_argument("--training-selection", type=Path, help="JSON with explicit distinct train image IDs")
    parser.add_argument("--validation-images", type=int, help="Optional validation subset size; default: all validation images")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timesteps", type=int, default=100)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--resume", type=Path, help="Continue up to --steps total optimizer steps")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--samples", type=int, default=16)
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
