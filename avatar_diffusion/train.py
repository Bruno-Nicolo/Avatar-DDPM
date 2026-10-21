"""Train the unconditional or text-conditioned 32×32 DDPM on the saved train/validation splits."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from avatar_diffusion.data import read_attributes, split_names
from avatar_diffusion.dataset import AvatarDataset
from avatar_diffusion.ddpm import DDPM, UNet
from avatar_diffusion.captions import Vocabulary
from avatar_diffusion.conditional_unet import ConditionalUNet
from avatar_diffusion.reproducibility import configure
from avatar_diffusion.training_metrics import memory_usage, sample_grid, validation_loss, prepare_batch


# Fixed project settings keep the CLI focused on the training run.
DATA_ROOT = Path("data/raw/cartoonset10k")
MANIFEST = Path("data/prepared/manifest.json")
VOCABULARY = Path("data/prepared/vocab.json")
BASE_CHANNELS = 32
TIMESTEPS = 100
SEED = 42
LOG_EVERY = 25
EVAL_EVERY = 250
SAMPLE_COUNT = 4

# Optional semantic training uses the recipe of the user-selected demo.
ATTRIBUTE_WEIGHTS = {
    "face_color": 0.02, "face_shape": 0.01, "hair": 0.03,
    "hair_color": 0.01, "facial_hair": 0.01, "glasses": 0.01,
}
ATTRIBUTE_ALPHA_FLOOR = 0.001


def load_training_data(args: argparse.Namespace):
    """Load train/validation datasets and the optional training vocabulary."""
    vocabulary = Vocabulary.load(VOCABULARY) if args.conditional else None
    train_data = AvatarDataset(MANIFEST, DATA_ROOT, "train", args.images, vocabulary)
    validation_data = AvatarDataset(MANIFEST, DATA_ROOT, "validation", vocabulary=vocabulary)
    if set(train_data.names) & set(validation_data.names):
        raise ValueError("Train and validation splits overlap")
    return vocabulary, train_data, validation_data


def training_config(args, vocabulary, train_data, validation_data) -> dict:
    """Describe the model, training data counts and fixed evaluation seeds."""
    config = {
        "architecture": "gelu_course",
        "base_channels": BASE_CHANNELS, "timesteps": TIMESTEPS,
        "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "seed": SEED, "train_count": len(train_data),
        "validation_count": len(validation_data),
        "validation_seed": SEED + 10_000,
        "sample_seeds": list(range(SEED + 20_000, SEED + 20_000 + SAMPLE_COUNT)),
    }
    if args.attribute_teacher:
        config["training_captions"] = {
            "policy": "practical",
            "batches_per_epoch": math.ceil(len(train_data) / args.batch_size),
        }
        config["attribute_conditioning"] = {
            "teacher": str(args.attribute_teacher), "weights": ATTRIBUTE_WEIGHTS,
            "alpha_floor": ATTRIBUTE_ALPHA_FLOOR,
        }
    if vocabulary is not None:
        config["text"] = {"tokens": list(vocabulary.tokens), "max_length": vocabulary.max_length}
    return config


def prepare_teacher(args, device, train_data):
    """Load the optional semantic teacher and map complete captions to their labels."""
    if args.attribute_teacher is None:
        return None, {}

    from avatar_diffusion.attribute_conditioning import load_teacher, semantic_targets
    teacher, saved = load_teacher(args.attribute_teacher, device, ATTRIBUTE_WEIGHTS)
    manifest = json.loads(MANIFEST.read_text())
    train_names = set(split_names(manifest, "train"))
    if set(saved["training_images"]) != train_names:
        raise ValueError("Semantic teacher must use the manifest train split")

    attributes_by_ids = {}
    for name, (ids, _) in zip(train_data.names, train_data.encoded):
        key = tuple(ids.tolist())
        attributes = read_attributes((DATA_ROOT / name).with_suffix(".csv"))
        if key in attributes_by_ids and semantic_targets(attributes_by_ids[key]) != semantic_targets(attributes):
            raise ValueError("Identical captions have conflicting targets")
        attributes_by_ids[key] = attributes
    return teacher, attributes_by_ids


def train(args: argparse.Namespace) -> dict:
    """Train from scratch with shuffled batches, fixed validation and saved model weights."""
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("steps and batch-size must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning-rate must be finite and positive")
    if args.attribute_teacher and not args.conditional:
        raise ValueError("An attribute teacher requires --conditional")
    if (args.output / "checkpoint.pt").exists():
        raise ValueError("Output already has a checkpoint; choose a new output directory")

    configure(SEED, threads=4)
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # Both splits load images into RAM; the vocabulary is used only with text conditioning.
    vocabulary, train_data, validation_data = load_training_data(args)
    arguments = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config = training_config(args, vocabulary, train_data, validation_data)

    if vocabulary is not None:
        denoiser = ConditionalUNet(len(vocabulary.tokens), vocabulary.max_length, BASE_CHANNELS)
    else:
        denoiser = UNet(BASE_CHANNELS)
    model = DDPM(denoiser, TIMESTEPS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

    teacher, attributes_by_ids = prepare_teacher(args, device, train_data)
    weights = ATTRIBUTE_WEIGHTS if teacher is not None else {}

    generator = torch.Generator().manual_seed(SEED)
    sampler = None
    if teacher is not None:
        from avatar_diffusion.training_sampling import conditioning_sampling_weights
        from avatar_diffusion.attribute_conditioning import semantic_targets
        targets = torch.tensor([semantic_targets(attributes_by_ids[tuple(ids.tolist())])
                                for ids, _ in train_data.encoded])
        sampling_weights, config["conditioning_sampling"] = conditioning_sampling_weights(targets)
        sampler = WeightedRandomSampler(sampling_weights, len(train_data), replacement=True, generator=generator)
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=sampler is None,
                        sampler=sampler, num_workers=0, generator=generator)

    step, examples_seen, training_seconds = 0, 0, 0.0
    loss_history, batch_sizes, logs, validations = [], [], [], []
    best_validation = float("inf")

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
        # Save inference inputs and evaluation metadata; optimizer and RNG stay in memory.
        snapshot = {
            "model": model.state_dict(), "config": config,
            "step": step, "examples_seen": examples_seen,
            "training_images": train_data.names, "validation_images": validation_data.names,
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
    evaluate()
    save_checkpoint(args.output / "checkpoint.pt")
    save_history()
    iterator = iter(loader)
    images_window = 0
    loss_window, mse_window = 0.0, 0.0
    attribute_windows = dict.fromkeys(weights, 0.0)

    # A new iterator starts the next shuffled epoch, including its final partial batch.
    while step < args.steps:
        started = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)

        targets, coarse = None, None
        if teacher is not None:
            # Regenerate training captions and labels together; inference prompts stay unchanged.
            from avatar_diffusion.training_captions import augment_batch
            batch, targets, coarse = augment_batch(
                batch, vocabulary, attributes_by_ids, SEED, step,
                batches_per_epoch=config["training_captions"]["batches_per_epoch"],
            )
            coarse = {field: values.to(device) for field, values in coarse.items()}
            targets = targets.to(device)

        clean, context = prepare_batch(model, batch, device)
        # Each image gets its own noise level and Gaussian target for the network to predict.
        timesteps = torch.randint(TIMESTEPS, (len(clean),), device=device)
        noise = torch.randn_like(clean)

        components = {}
        if teacher is not None:
            from avatar_diffusion.attribute_conditioning import conditioning_loss
            mse, components = conditioning_loss(
                model, teacher, clean, timesteps, noise, context, targets,
                weights, coarse, ATTRIBUTE_ALPHA_FLOOR,
            )
        else:
            mse = model.loss(clean, timesteps, noise, context)

        # Noise MSE is the base objective; teachers optionally add weighted attribute errors.
        loss = mse + sum(weights[field] * value for field, value in components.items())
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"Non-finite training loss at step {step + 1}")

        # Clear old gradients, differentiate this batch loss, then update the weights.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_history.append(loss.item())
        batch_sizes.append(len(clean))
        step += 1
        examples_seen += len(clean)
        training_seconds += time.perf_counter() - started

        # Weight averages by image count so a smaller final batch contributes proportionally.
        images_window += len(clean)
        loss_window += loss_history[-1] * len(clean)
        mse_window += mse.item() * len(clean)
        for field, value in components.items():
            attribute_windows[field] += value.item() * len(clean)

        if step % LOG_EVERY == 0 or step == args.steps:
            row = {
                "step": step, "train_mse": mse_window / images_window,
                "train_loss": loss_window / images_window, "examples_seen": examples_seen,
                "epochs_seen": examples_seen / len(train_data),
            }
            if weights:
                row["attribute_ce_alpha_weighted"] = {
                    field: value / images_window for field, value in attribute_windows.items()
                }
            logs.append(row)
            print(json.dumps(row), flush=True)
            images_window = 0
            loss_window, mse_window = 0.0, 0.0
            attribute_windows = dict.fromkeys(weights, 0.0)

        if step % EVAL_EVERY == 0 or step == args.steps:
            evaluate()
            save_checkpoint(args.output / "checkpoint.pt")
            save_history()

    result = {
        "device": str(device), "steps": step, "parameters": sum(p.numel() for p in model.parameters()),
        "train_images": len(train_data), "validation_images": len(validation_data),
        "examples_seen": examples_seen, "epochs_seen": examples_seen / len(train_data),
        "sampling_with_replacement": sampler is not None,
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
    parser.add_argument("--conditional", action="store_true", help="Condition generation on caption text")
    parser.add_argument("--attribute-teacher", type=Path,
                        help="Optional semantic teacher; enables balanced sampling and practical captions")
    parser.add_argument("--images", type=int, help="Number of training images; default: the full train split")
    parser.add_argument("--output", type=Path, default=Path("data/runs/training"), help="Directory for this run")

    parser.add_argument("--steps", type=int, default=1000, help="Number of optimizer updates")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    return parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
