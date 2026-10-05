# Isolated color and shape edits: width-64 pilot at 4,000 updates

Fixed diagnostic on the same eight validation prompts and seeds 0–1 as the 128-image pilot. No model changes or additional training. Every original/color-edit/shape-edit triplet is retained: 48 images, 16 comparisons per attribute.

Mean pixel RMSE is **0.015821 for color edits**, **0.007043 for shape edits**, versus **0.296643 for changing seed**. Fixed-corruption noise-MSE ratios are **1.00268** and **1.00067** for color and shape. Samples remain blurred and nearly identical within each seed. No useful semantic control or image-quality success is demonstrated, and no semantic accuracy score is assigned.

- `protocol.json`: frozen checkpoint hash, endpoint, selection, seed and edit rules.
- `manifest.json`: unchanged pilot manifest; retained test/OOD records are not used.
- `selection.json`: exact original/edited attributes and prompts, training references and source hashes.
- `samples.pt`: tensor shaped `[8 prompts, 2 seeds, 3 variants, 3 RGB channels, 64, 64]`; variant order is original, color, shape.
- `metrics.json`: every per-pair pixel distance and fixed-corruption noise comparison.
- `pairs-seed*-*.png`: all paired samples in consecutive groups of four, beside the original source image.
- `shape-references.png`, `color-references.png`: training-only labeled source references.
- `SHA256SUMS`: complete artifact checksums.

From the repository root, regenerate into a separate output directory:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_prompt_edits \
  --checkpoint checkpoints/conditional-64x64-128-pilot-step4000/checkpoint.pt \
  --manifest checkpoints/conditional-64x64-128-prompt-edits-step4000/manifest.json \
  --output data/runs/64x64/reproduced-prompt-edits-step4000
```

The module freezes the selection before sampling and rejects reusing an output directory with different sources, weights or prompts. Both original seeds match the previous pilot's saved validation tensors exactly. Repeated evaluation, all saved pixel distances and checksums are verified. The full suite passes 47 tests.

See the [diagnostic report](../../docs/prompt-edits-64x64.md) for interpretation and limits.

![Seed 0, prompts 0–3](pairs-seed0-00-03.png)
![Seed 0, prompts 4–7](pairs-seed0-04-07.png)
![Seed 1, prompts 0–3](pairs-seed1-00-03.png)
![Seed 1, prompts 4–7](pairs-seed1-04-07.png)
