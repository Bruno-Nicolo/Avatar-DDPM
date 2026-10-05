"""Compare fixed-corruption predictions before and after the four-target continuation."""

import hashlib
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from avatar_diffusion.data import load_normalized_image, read_attributes
from avatar_diffusion.captions import caption_from_attributes
from avatar_diffusion.sample_conditional import load_model


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    artifact = Path(__file__).resolve().parent
    protocol = json.loads((artifact / "protocol.json").read_text())
    results = {}
    reference_names = None
    for updates in (8000, 12000):
        path = artifact.parent / f"conditional-64x64-width64-step{updates}/checkpoint.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != protocol["control_checkpoints"][str(updates)]:
            raise ValueError("Control checkpoint changed")
        model, vocabulary, saved = load_model(path)
        names = saved["training_images"]
        if reference_names is not None and names != reference_names:
            raise ValueError("Compare the same four targets")
        reference_names = names
        raw = Path("data/raw/cartoonset10k")
        clean = torch.stack([torch.from_numpy(load_normalized_image(raw / name, 64)) for name in names])
        prompts = [caption_from_attributes(read_attributes((raw / name).with_suffix(".csv"))) for name in names]
        encoded = [vocabulary.encode(prompt) for prompt in prompts]
        ids, valid = (torch.stack([torch.from_numpy(row[field]) for row in encoded]) for field in range(2))
        context = model.denoiser.encode_text(ids, valid)
        noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(protocol["teacher_forced_seed"]))
        foreground = (clean < 0.96).any(1).any(0)
        rows, batches = [], [clean]
        for step in protocol["teacher_forced_timesteps"]:
            times = torch.full((len(clean),), step, dtype=torch.long)
            noisy = model.noisy_image(clean, times, noise)
            predicted = model.predict(noisy, times, context)
            error = (predicted - noise).square()
            alpha = model.cumulative_alphas[step]
            x0 = ((noisy - (1 - alpha).sqrt() * predicted) / alpha.sqrt()).clamp(-1, 1)
            batches.append(x0)
            rows.append({"timestep": step, "noise_mse": error.mean().item(),
                         "foreground_noise_mse": error[:, :, foreground].mean().item(),
                         "background_noise_mse": error[:, :, ~foreground].mean().item(),
                         "clipped_x0_foreground_rmse": ((x0[:, :, foreground] - clean[:, :, foreground]).square().mean() / 4).sqrt().item(),
                         "per_target_clipped_x0_foreground_rmse": ((x0[:, :, foreground] - clean[:, :, foreground]).square().mean((1, 2)) / 4).sqrt().tolist()})
        sheet = Image.new("RGB", (len(batches) * 96, len(names) * 116), "white")
        draw = ImageDraw.Draw(sheet)
        for col, batch in enumerate(batches):
            for row, image in enumerate(batch):
                pixels = ((image + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
                sheet.paste(Image.fromarray(pixels).resize((96, 96), Image.Resampling.NEAREST), (col * 96, row * 116))
                draw.text((col * 96, row * 116 + 98), "target" if col == 0 else f"t={rows[col-1]['timestep']}", fill="black")
        sheet.save(artifact / f"teacher-forced-step{updates}.png")
        results[str(updates)] = {"training_images": names, "foreground_pixels": int(foreground.sum()), "rows": rows}
    results["protocol"] = {"noise_seed": protocol["teacher_forced_seed"], "noise": "same tensor across both models and timesteps", "foreground": "union of four target masks; any RGB channel below 0.98"}
    (artifact / "denoising-diagnostic.json").write_text(json.dumps(results, indent=2) + "\n")
    # Replay the cached exact symptom; diagnosis does not change the sampler or model.
    counts = [json.loads((artifact.parent / f"conditional-64x64-width64-step{s}/overfit-gate.json").read_text())["accepted_total"] for s in (8000, 12000)]
    print(json.dumps({"accepted_before_after": counts, "reconstruction_regression_reproduced": counts[1] < counts[0], "rows": {k:v['rows'] for k,v in results.items() if k != 'protocol'}}, indent=2))


if __name__ == "__main__":
    main()
