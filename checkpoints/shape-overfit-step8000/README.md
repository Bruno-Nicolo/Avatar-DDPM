# Two-shape overfit checkpoint at step 8,000

This snapshot preserves the four-image experiment in [the shape-overfit report](../../docs/shape-overfit.md). The manifest selects two training and two validation avatars for each of shapes 0 and 5 at face color 6. The 15-entry vocabulary is fitted on the four training captions. Test and compositional-OOD images are not used in training or this evaluation.

`checkpoint.pt` contains the model, optimizer, sampler cursor, random states, configuration, and training history. `evaluation-metrics.json` records 16 seeds for both shape prompts and the saved full-split attribute judge's predictions. `examples.png` shows eight of the paired seeds. The step-4,000 metrics show the earlier response. `SHA256SUMS` covers every other file here.

From the repository root, reproduce the step-8,000 evaluation with:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_shape_overfit \
  --checkpoint checkpoints/shape-overfit-step8000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/reproduced-shape-overfit --count 16
```

The held-out four-image validation noise MSE is a small diagnostic. The 16-seed generated samples are from captions seen in training. Their shape association does not prove independent attribute control or compositional generalization.
