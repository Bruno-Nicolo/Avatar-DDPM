"""Check prompt-to-target reconstruction on a tiny training subset across seeds."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.data import read_attributes, load_normalized_image
from avatar_diffusion.evaluate_overfit import compare_targets
from avatar_diffusion.sample_conditional import load_model, load_reference_model, sample_prompt
from avatar_diffusion.training_metrics import memory_usage


def evaluate(checkpoint: Path, data_root: Path, output: Path, count: int = 16, reference: bool = False):
    """Pair every prompt with every seed and score matches to the requested target."""
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    loader = load_reference_model if reference else load_model
    model, vocabulary, saved = loader(checkpoint)
    names = saved["training_images"]
    if not 2 <= len(names) <= 8 or count < 1:
        raise ValueError("Use 2–8 training targets and at least one seed")
    targets = torch.stack([torch.from_numpy(load_normalized_image(data_root / name)) for name in names])
    prompts = [caption_from_attributes(read_attributes((data_root / name).with_suffix(".csv"))) for name in names]
    started = time.perf_counter()
    samples = torch.stack([sample_prompt(model, vocabulary, prompt, seed)
                           for prompt in prompts for seed in range(count)])
    seconds = time.perf_counter() - started
    with torch.no_grad():
        encoded = [vocabulary.encode(prompt) for prompt in prompts]
        ids = torch.stack([torch.from_numpy(pair[0]) for pair in encoded])
        valid = torch.stack([torch.from_numpy(pair[1]) for pair in encoded])
        context = model.denoiser.encode_text(ids, valid)
        generator = torch.Generator().manual_seed(10042)
        noise = torch.randn(targets.shape, generator=generator)
        correct_losses, shuffled_losses = [], []
        for step in (10, 30, 50, 70, 90):
            timesteps = torch.full((len(targets),), min(step, len(model.betas) - 1), dtype=torch.long)
            correct_losses.append(model.loss(targets, timesteps, noise, context).item())
            shuffled = (context[0].roll(1, 0), context[1].roll(1, 0))
            shuffled_losses.append(model.loss(targets, timesteps, noise, shuffled).item())
        diversity = []
        for group in samples.reshape(len(targets), count, -1):
            distances = torch.pdist((group + 1) / 2) / (group.shape[1] ** 0.5)
            diversity.append(distances.mean().item() if count > 1 else None)
    result = compare_targets(samples, targets)
    result.update(correct_caption_noise_mse=sum(correct_losses) / len(correct_losses),
                  shuffled_caption_noise_mse=sum(shuffled_losses) / len(shuffled_losses),
                  per_prompt_pairwise_pixel_rmse=diversity)
    confusion = [[0] * len(names) for _ in names]
    correct, accepted = 0, 0
    for index, row in enumerate(result["samples"]):
        requested = index // count
        row.update(prompt_index=requested, seed=index % count)
        confusion[requested][row["nearest_target"]] += 1
        correct += row["nearest_target"] == requested
        accepted += row["nearest_target"] == requested and row["matched"]
    result.update(training_images=names, prompts=prompts, seeds=list(range(count)),
                  checkpoint_step=saved["step"], device="cpu", torch_version=str(torch.__version__),
                  nearest_prompt_accuracy=correct / len(samples),
                  accepted_prompt_accuracy=accepted / len(samples), confusion=confusion,
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  sampling_seconds=seconds, seconds_per_sample=seconds / len(samples),
                  parameters=sum(p.numel() for p in model.parameters()),
                  **memory_usage(torch.device("cpu")))
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    torch.save(samples, output / "samples.pt")
    # Rows identify prompts; columns reuse the same seeds for every prompt.
    sheet = Image.new("RGB", ((count + 1) * 96, len(names) * 120), "white")
    draw = ImageDraw.Draw(sheet)
    for row, target in enumerate(targets):
        for column, image in enumerate([target, *samples[row * count:(row + 1) * count]]):
            pixels = ((image + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
            sheet.paste(Image.fromarray(pixels).resize((96, 96), Image.Resampling.NEAREST), (column * 96, row * 120))
            draw.text((column * 96, row * 120 + 98), f"target {row}" if column == 0 else f"seed {column - 1}", fill="black")
    sheet.save(output / "samples.png")
    print(json.dumps({key: result[key] for key in ("nearest_prompt_accuracy", "accepted_prompt_accuracy", "confusion", "sampling_seconds")}, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/cartoonset10k"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/conditional-coverage"))
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--reference", action="store_true", help="Evaluate original SiLU checkpoints explicitly")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data_root, args.output, args.count, args.reference)


if __name__ == "__main__":
    main()
