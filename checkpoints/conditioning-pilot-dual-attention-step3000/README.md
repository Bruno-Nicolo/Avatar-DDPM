# Matched 3,000-step dual-attention pilot

This artifact preserves the attention-only 8×8 control and the new 16×16+8×8 model trained from scratch. Both use 1,024 training images, 128 validation images, full structured captions, the same training-only vocabulary, seed 42, batch size 16, AdamW 2e-4, and 3,000 updates (48,000 examples). The completed historical control run was reused after checking source fingerprints, IDs, vocabulary, manifest, and environment. The new run uses the same environment. Shared initial weights are equal under the same seed; only the added attention has new parameters.

`control/` and `intervention/` contain the fixed final checkpoints, training configurations and histories, training metrics, current validation evaluation metrics, all 128 generated tensors per model, and example grids. `manifest.json` and `vocab.json` preserve the pilot inputs. `comparison.json` records the matched-protocol checks and the predefined gate. Four comparison sheets include all 32 original/shape-edit pairs with seed zero. All evaluations use validation, with no test or OOD pixels.

Reproduce the training with the command in [the experiment report](../../docs/conditioning-dual-attention-pilot.md), and repeat its two validation evaluation commands. To reproduce the saved comparison directly:

```sh
.venv/bin/python -m avatar_diffusion.compare_dual_attention \
  --control-checkpoint checkpoints/conditioning-pilot-dual-attention-step3000/control/checkpoint.pt \
  --variant-checkpoint checkpoints/conditioning-pilot-dual-attention-step3000/intervention/checkpoint.pt \
  --control-metrics checkpoints/conditioning-pilot-dual-attention-step3000/control/metrics.json \
  --variant-metrics checkpoints/conditioning-pilot-dual-attention-step3000/intervention/metrics.json \
  --output data/runs/dual-attention-saved-comparison/comparison.json
```

The intervention lowers validation noise MSE from 0.024740 to 0.024181 and increases mean shape-edit pixel RMSE from 0.00248 to 0.00626. It nevertheless changes the judged shape in 0/32 edits, and its shuffled/correct noise-MSE ratio is only 1.00893. Joint shape response/target match/color retention is 0/32; original color matches are 11/64, below the required 20/64. The predefined gate fails, so this pilot does not justify a larger full-split run.

The judge's real pilot-validation shape accuracy is 69.53%, and its generated-image accuracy is not established. Increased pixel sensitivity does not prove correct shape control. No calibrated single-AI visual target-match score is reported. This is one bounded validation pilot, not an OOD-generalization or image-quality benchmark.

`SHA256SUMS` covers all artifact files except itself. Checkpoint inference for both models was verified to reproduce saved original and shape-edit tensors exactly. Training time, sampling time, process memory, counts, captions, predictions and individual distances are retained in the JSON files.
