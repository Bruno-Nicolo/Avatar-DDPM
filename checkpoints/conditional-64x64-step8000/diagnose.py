"""Compare fixed-corruption denoising of the four known targets at both resolutions."""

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
    raw = Path("data/raw/cartoonset10k")
    results = {}
    for size, checkpoint in ((32, artifact.parent / "conditional-32x32-step8000/checkpoint.pt"),
                             (64, artifact / "checkpoint.pt")):
        model, vocabulary, saved = load_model(checkpoint)
        names = saved["training_images"]
        clean = torch.stack([torch.from_numpy(load_normalized_image(raw / name, size)) for name in names])
        prompts = [caption_from_attributes(read_attributes((raw / name).with_suffix(".csv"))) for name in names]
        encoded = [vocabulary.encode(prompt) for prompt in prompts]
        ids, valid = (torch.stack([torch.from_numpy(row[field]) for row in encoded]) for field in range(2))
        context = model.denoiser.encode_text(ids, valid)
        noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(10042))
        foreground = (clean < 0.96).any(1).any(0)
        rows = []
        images = [clean]
        for step in (0, 9, 29, 49, 69, 89, 99):
            times = torch.full((4,), step, dtype=torch.long)
            noisy = model.noisy_image(clean, times, noise)
            prediction = model.predict(noisy, times, context)
            alpha = model.cumulative_alphas[step]
            reconstructed = ((noisy - (1 - alpha).sqrt() * prediction) / alpha.sqrt()).clamp(-1, 1)
            images.append(reconstructed)
            row = {"timestep": step, "signal_to_noise_ratio": (alpha / (1 - alpha)).item(),
                   "noise_mse": (prediction - noise).square().mean().item(),
                   "clipped_x0_full_image_rmse": ((reconstructed - clean).square().mean() / 4).sqrt().item(),
                   "clipped_x0_foreground_rmse": ((reconstructed[:, :, foreground] - clean[:, :, foreground]).square().mean() / 4).sqrt().item()}
            rows.append(row)
        sheet = Image.new("RGB", (8 * 96, 4 * 116), "white")
        draw = ImageDraw.Draw(sheet)
        for column, batch in enumerate(images):
            for prompt, image in enumerate(batch):
                pixels = ((image + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
                sheet.paste(Image.fromarray(pixels).resize((96, 96), Image.Resampling.NEAREST),
                            (column * 96, prompt * 116))
                label = "target" if column == 0 else f"t={rows[column - 1]['timestep']}"
                draw.text((column * 96, prompt * 116 + 98), label, fill="black")
        sheet.save(artifact / f"teacher-forced-{size}.png")
        results[str(size)] = {"training_images": names, "noise_seed": 10042,
                              "noise_protocol": "one CPU tensor at each resolution, reused across timesteps",
                              "foreground": "union of four targets, any channel below normalized 0.96 (RGB below 0.98)",
                              "rows": rows}
    (artifact / "denoising-diagnostic.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
