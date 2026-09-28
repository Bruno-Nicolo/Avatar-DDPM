# Full-split conditional DDPM, step 5,000

This snapshot preserves the first full-split text-conditioned run and its negative control evaluation. The model trained from scratch on 7,757 images with the two-layer Transformer and 8×8 cross-attention architecture. The saved split and vocabulary were fitted without test or OOD data.

The model reached fixed validation noise MSE 0.018183, versus 0.018402 for the unconditional baseline. Prompt control was weak: for 32 sampled ordinary test descriptions, a separately trained face-color judge matched 10.94% of generated originals, and a color-only prompt edit changed its prediction for 3.13%. Across 32 sampled held-out descriptions, the color-edit prediction change rate was zero. The face-shape judge performed poorly on real OOD images, so its generated OOD shape scores are inconclusive. See `conditioning-metrics.json` and [the methods document](../../docs/conditioning-evaluation.md) for the full protocol and limitations.

Files:

- `checkpoint.pt`: complete PyTorch training snapshot (model, optimizer, RNG, sampler, configuration).
- `config.json`, `training-metrics.json`, `training-history.json`, `sample-prompts.json`, and `validation-samples.png`: original run records.
- `attribute-probe.pt`, `attribute-probe-metrics.json`, `attribute-probe-history.json`: face-color/shape judge trained only on real training images, selected on validation.
- `conditioning-metrics.json`, `conditioning-examples.png`, `conditioning-samples.pt`: ordinary/OOD paired-prompt evaluation and 256 generated samples.
- `SHA256SUMS`: integrity hashes for the files above.

The 5,000-step training used CPU and took 3,043.46 seconds of data loading and optimizer updates, plus 123.56 seconds of validation and 10.57 seconds of sampling. Peak process RSS was 440.16 MiB. The evaluation generated 256 samples in 105.73 seconds on CPU.

For prompt inference, use an exact structured caption from `sample-prompts.json` or `conditioning-metrics.json`:

```sh
.venv/bin/python -m avatar_diffusion.sample_conditional \
  --checkpoint checkpoints/conditional-full-32x32-step5000/checkpoint.pt \
  --prompt 'PASTE_A_SAVED_CAPTION' --seed 0 \
  --output data/runs/conditional-full-prompt.png
```

The original dataset and `data/prepared/manifest.json` are required to reproduce the evaluation. Keep this versioned snapshot unchanged. New experiments belong under ignored `data/runs/`.
