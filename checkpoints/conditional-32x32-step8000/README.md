# Conditional DDPM: four-image checkpoint at step 8,000

This snapshot preserves the completed text-conditioning smoke test. The denoiser, two-layer Transformer text encoder, and cross-attention were trained from scratch on four training captions and images. The model memorizes these four pairs; it is not the full-split conditional model or evidence of compositional generalization.

- `checkpoint.pt`: PyTorch format-3 snapshot with model, AdamW optimizer, RNG, sampler cursor, configuration, and training history. It embeds the training-only vocabulary.
- `config.json`: run configuration and launch arguments.
- `training-metrics.json`: training runtime, validation noise MSE, and parameter count.
- `sample-prompts.json` and `validation-samples.png`: fixed-seed validation prompts and generated examples.
- `overfit-metrics.json` and `overfit-samples.png`: four requested targets × 16 seeds, per-sample decisions and contact sheet.
- `SHA256SUMS`: SHA-256 checksums for the files above.

The four-prompt test found nearest-target accuracy 64/64 and strict foreground-distance acceptance 63/64. The fixed-corruption noise MSE was 0.004743 with correct captions versus 0.051874 with captions cyclically shuffled. The model has 413,635 parameters; measured training updates and data loading took 320.17 seconds on CPU, with a restart at step 4,000.

Inference with one of the exact training captions listed in `overfit-metrics.json`:

```sh
.venv/bin/python -m avatar_diffusion.sample_conditional \
  --checkpoint checkpoints/conditional-32x32-step8000/checkpoint.pt \
  --prompt 'PASTE_AN_EXACT_CAPTION_FROM_OVERFIT_METRICS' \
  --seed 17 --output data/runs/conditional-prompt.png
```

Resume in a new ignored run directory, with the same device and environment, after confirming the original dataset and vocabulary are present:

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --images 4 --validation-images 4 --batch-size 4 --samples 4 \
  --steps 10000 --device cpu --threads 4 \
  --output data/runs/conditional-overfit-continuation \
  --resume checkpoints/conditional-32x32-step8000/checkpoint.pt
```

The resume mechanism checks the saved configuration, environment, selected image and metadata hashes, and tokenizer. Keep this versioned snapshot unchanged; use `data/runs/` for mutable experiments.
