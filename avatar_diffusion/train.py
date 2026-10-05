"""Train the unconditional or text-conditioned DDPM on the saved train/validation splits."""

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
from avatar_diffusion.captions import CAPTION_STYLES, Vocabulary
from avatar_diffusion.text_encoder import ConditionalUNet, DualResolutionConditionalUNet, MultiScaleConditionalUNet, conditioning_name
from avatar_diffusion.reproducibility import configure, environment, capture_rng, restore_rng
from avatar_diffusion.training_metrics import memory_usage, sample_grid, validation_loss, prepare_batch


CHECKPOINT_VERSION = 3


def train(args: argparse.Namespace) -> dict:
    """Train in shuffled epochs with fixed validation, samples, and resumable cursors."""
    if min(args.steps, args.batch_size, args.log_every, args.checkpoint_every, args.eval_every, args.samples) < 1:
        raise ValueError("Counts and intervals must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning-rate must be finite and positive")
    configure(args.seed, args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if not args.conditional and (args.conditioning != "attention" or args.caption_style != "full"):
        raise ValueError("Text-conditioning options require --conditional")
    vocabulary = Vocabulary.load(args.vocab) if args.conditional else None
    caption_fields = CAPTION_STYLES[args.caption_style]
    train_data = AvatarDataset(args.manifest, args.data_root, "train", args.images, vocabulary, caption_fields)
    validation_data = AvatarDataset(args.manifest, args.data_root, "validation", args.validation_images, vocabulary, caption_fields)
    if train_data.image_size != validation_data.image_size:
        raise ValueError("Train and validation resolutions differ")
    if set(train_data.names) & set(validation_data.names):
        raise ValueError("Train and validation splits overlap")
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config = {
        "base_channels": args.base_channels, "timesteps": args.timesteps,
        "schedule": "linear_1000_scaled", "image_size": train_data.image_size, "coordinate_channels": True,
        "batch_size": args.batch_size, "seed": args.seed,
        "optimizer": {"name": "AdamW", "lr": args.learning_rate, "betas": [0.9, 0.999],
                      "eps": 1e-8, "weight_decay": 0.01},
        "device": str(device), "environment": environment(),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "train_source_sha256": train_data.fingerprint(),
        "validation_source_sha256": validation_data.fingerprint(),
        "preprocessing": train_data.preprocessing,
        "train_count": len(train_data), "validation_count": len(validation_data),
        "validation_seed": args.seed + 10_000,
        "sample_seeds": list(range(args.seed + 20_000, args.seed + 20_000 + args.samples)),
        "loader": {"workers": 0, "shuffle": "seed_plus_epoch", "drop_last": False},
    }
    if vocabulary is not None:
        conditioning = conditioning_name(args.conditioning, train_data.image_size)
        config["text"] = {"tokens": list(vocabulary.tokens), "max_length": vocabulary.max_length,
                          "width": 64, "layers": 2, "heads": 4, "conditioning": conditioning}
        architecture = {"attention": ConditionalUNet, "attention-dual": DualResolutionConditionalUNet,
                        "multiscale-film": MultiScaleConditionalUNet}[args.conditioning]
        if args.caption_style != "full":
            config["text"]["caption_style"] = args.caption_style
        denoiser = architecture(len(vocabulary.tokens), vocabulary.max_length, args.base_channels, train_data.image_size)
    else:
        denoiser = UNet(args.base_channels, train_data.image_size)
    model = DDPM(denoiser, args.timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    training_generator = torch.Generator().manual_seed(args.seed)
    sampler = EpochBatchSampler(len(train_data), args.batch_size, args.seed)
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

    model.train()
    if step == 0:
        evaluate()
        save_checkpoint(args.output / "checkpoint.pt")
        save_history()
    iterator = iter(loader)
    data_window, update_window, images_window = 0.0, 0.0, 0
    max_gradient_norm = 0.0
    loss_window = 0.0
    while step < args.steps:
        started = time.perf_counter()
        try:
            clean = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            clean = next(iterator)
        data_seconds = time.perf_counter() - started
        started = time.perf_counter()
        clean, context = prepare_batch(model, clean, device)
        timesteps = torch.randint(args.timesteps, (len(clean),), generator=training_generator).to(device)
        noise = torch.randn(clean.shape, generator=training_generator).to(device)
        loss = model.loss(clean, timesteps, noise, context)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite training loss at step {step + 1}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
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
        max_gradient_norm = max(max_gradient_norm, gradient_norm)
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, "train_mse": loss_window / images_window, "examples_seen": examples_seen,
                   "epochs_seen": examples_seen / len(train_data), "data_seconds": data_window,
                   "update_seconds": update_window, "images_per_second": images_window / (data_window + update_window),
                   "max_gradient_norm": max_gradient_norm, **memory_usage(device)}
            logs.append(row)
            print(json.dumps(row), flush=True)
            data_window, update_window, images_window, max_gradient_norm, loss_window = 0.0, 0.0, 0, 0.0, 0.0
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
    parser.add_argument("--conditional", action="store_true", help="Train text encoder and cross-attention from scratch")
    parser.add_argument("--conditioning", choices=("attention", "attention-dual", "multiscale-film"), default="attention")
    parser.add_argument("--caption-style", choices=tuple(CAPTION_STYLES), default="full")
    parser.add_argument("--vocab", type=Path, default=Path("data/prepared/vocab.json"))
    parser.add_argument("--manifest", type=Path, default=Path("data/prepared/manifest.json"))
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/unconditional-baseline"))
    parser.add_argument("--images", type=int, help="Optional training subset size; default: all training images")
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
