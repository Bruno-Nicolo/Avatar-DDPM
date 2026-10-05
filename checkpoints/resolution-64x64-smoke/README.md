# 64×64 pipeline check

This artifact records a functional check, not a trained main solution or a quality comparison with 32×32. No test or compositional-OOD pixels were used. The source images are resized directly with Lanczos, composited on white, and normalized to [-1, 1].

`manifest.json` and `vocab.json` preserve the full deterministic split and training-only vocabulary at 64×64. `probe-smoke-manifest.json` contains the first 128 sorted training IDs and 16 validation IDs from that split. Smoke models use the vocabulary of the full training split, as in the previous pipeline diagnostics.

The smoke runs train unconditional and conditional models for 20 updates, base channels 8, batch 4, and 25 diffusion steps. The probe uses one epoch and the same smoke subset. Its validation accuracy is only 18.75% for both attributes; its generated-image scores are functional checks and must not be used as scientific evidence.

The separate `conditional-overfit` checkpoint uses four training images, four validation images, base channels 32, 100 diffusion steps, and 1,000 updates. `conditional-overfit-evaluation` contains all 16 generations (four prompts × seeds 0–3), reconstruction metrics and the contact sheet. Accepted prompt matches are 0/16. Overfitting is not yet established.

Run from the repository root, using a new output directory:

```sh
PYTHONPATH=. .venv/bin/python checkpoints/resolution-64x64-smoke/run_smoke.py \
  --output data/runs/64x64/reproduced-smoke

.venv/bin/python -m avatar_diffusion.evaluate_conditional \
  --checkpoint checkpoints/resolution-64x64-smoke/conditional-overfit/checkpoint.pt \
  --count 4 --output data/runs/64x64/reproduced-overfit-evaluation
```

The smoke model/probe checkpoints are deliberately not archived. The four-target checkpoint is saved with optimizer, sampler and RNG state. Source-resolution comparison and generation grids retain all selected examples. See [experiment notes](../../docs/resolution-64x64.md) for training commands, results and the next gate.
