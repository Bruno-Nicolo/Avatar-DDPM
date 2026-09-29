# Matched two-shape overfit checkpoint at step 8,000

This snapshot preserves the matched-hair experiment documented in [the report](../../docs/shape-matched-overfit.md). The four training images form two pairs with shapes 0 and 5 at color 6. Within each pair, the avatars have the same hair group and hair color, no glasses, and no facial hair. The training-only captions still describe only face color and shape. The four validation images, architecture, vocabulary, seed, optimizer, and schedule match the previous [two-shape snapshot](../shape-overfit-step8000/README.md).

`checkpoint.pt` saves the model and full training state. `manifest.json`, `vocab.json`, the training and evaluation metrics, and the visual examples capture the exact run. The step-4,000 metrics record the intermediate response. The checksum file covers every other file in this directory.

To reproduce the final 16-seed evaluation from the repository root:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_shape_overfit \
  --checkpoint checkpoints/shape-matched-overfit-step8000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/reproduced-shape-matched-overfit --count 16
```

This is a tiny-set diagnostic. The matched model is sensitive to the caption during denoising, but its final same-seed samples change little when the shape word changes. No full-split or untouched test result is claimed.
