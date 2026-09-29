# Four-prompt shape×hair overfit checkpoint

This snapshot preserves the [factorial tiny-set experiment](../../docs/shape-hair-factorial.md). Its four training images combine shapes 0 and 5 with two hair groups at face color 6. Each caption names face color, face shape, and hair. The 22-entry vocabulary is built from those four training captions. The model and text encoder were initialized from scratch; `checkpoint.pt` continues `step8000.pt` exactly to step 12,000.

The predefined step-8,000 gate failed. Continuing to 12,000 was an exploratory training-set check. The later checkpoint produces the requested shape in 58/64 samples, changes judged shape in all 32 fixed-hair and fixed-seed comparisons, and reaches the requested nearest target in 64/64 samples. The saved validation noise MSE is best at step 8,000, so the later checkpoint must not be described as validation-selected or evidence of generalization.

`manifest.json` and `vocab.json` preserve the selected source records and training text. Both step-specific evaluation JSON files and contact sheets use seeds 0–15. `training-metrics.json` summarizes the full 12,000-step CPU run. `SHA256SUMS` covers every other file here.

From the repository root, reproduce the later paired evaluation with:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_shape_hair \
  --checkpoint checkpoints/shape-hair-factorial-step12000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/reproduced-shape-hair-factorial --count 16
```

The ordinary test and compositional-OOD images were not used in this tiny-set diagnostic. The next generalization check uses a separate balanced training pilot and validation prompts.
