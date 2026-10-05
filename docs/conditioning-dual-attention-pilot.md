# Controlled pilot: cross-attention at 16×16 and 8×8

## Fixed plan

The intervention adds one token cross-attention layer immediately after the U-Net's 16×16 down block. The 8×8 attention remains. There is no FiLM, change to captions, or pretrained component. The new layer uses the same four-head attention mechanism and text width 64. It has its own LayerNorm and attention weights. All parameters are trained from scratch.

The control is the existing 3,000-step `data/runs/conditioning-pilot-attention/checkpoint.pt`. Before using it, its source hashes, selected train/validation filenames, vocabulary, manifest hash, and software environment were checked against the current files. It is reused to avoid repeating an identical completed control run. Tests verify that seed 42 initializes all shared parameters identically in the two architectures and that both attention layers receive gradients. Exact continuation is tested for the new architecture.

Both runs use the balanced 1,024-image training subset, 128 validation images, full 18-attribute captions, training-only 135-token vocabulary, base width 32, 100 diffusion steps, AdamW at 2e-4, batch size 16, seed 42, four CPU threads, and 3,000 optimizer updates (48,000 examples). Intermediate validation selects no replacement for the predefined final-step comparison. The added parameters and runtime are part of the intervention; this is an equal-update comparison, not equal-compute or equal-parameter training.

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --conditioning attention-dual \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --steps 3000 --batch-size 16 --samples 2 --device cpu --threads 4 \
  --eval-every 500 --checkpoint-every 500 --log-every 100 \
  --output data/runs/conditioning-pilot-dual-attention
```

## Validation screening rule

Reevaluate both final-step checkpoints with the current validation-only evaluator: the same 32 validation IDs, selection seed 42, original-caption seeds 0 and 1, and distant color/shape edits. The caption-mixing diagnostic uses the corrected whole-validation-split rotation for both models. No ordinary-test or OOD pixel is used.

The preliminary gate requires at least 16/32 shape edits both changing the judged shape and reaching the requested judged shape while retaining the original judged color. It also requires at least 20/64 original generations matching their requested judged color and a shuffled/correct validation noise-MSE ratio above 1.03. Record color/shape diagnostics, paired pixel distances, parameter count, and training cost for both models. The gate is fixed before observing the intervention's generated validation samples.

The judge is imperfect on real validation shapes and is not calibrated on generated images. This gate is a development screen, not a semantic correctness or compositional-generalization claim. Pixel sensitivity alone does not pass it. The single-AI visual review failed real-image class calibration, so no visual exact-shape accuracy is reported. The original 14-pair validation selection can be inspected for both models as an additional subjective comparison.

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/conditioning-pilot-attention/checkpoint.pt \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --probe-manifest data/prepared/manifest.json \
  --validation-only --ordinary 32 --color-edit distant --shape-edit distant \
  --output data/runs/dual-attention-control-validation

.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/conditioning-pilot-dual-attention/checkpoint.pt \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --probe-manifest data/prepared/manifest.json \
  --validation-only --ordinary 32 --color-edit distant --shape-edit distant \
  --output data/runs/dual-attention-variant-validation

.venv/bin/python -m avatar_diffusion.compare_dual_attention
```

The comparison command checks training configuration equality except for the conditioning architecture, identical training examples and sampler cursor, evaluation/checkpoint hashes, attribute judge, prompt selections, edits, and noise-seed protocol. It computes the gate and produces four sheets containing all 32 same-seed original/shape-edit comparisons. Saved sample tensors also retain original seed-one images and color edits.

A failed gate ends this pilot without another full-split run. A passed gate would justify an independently checked shape assessment before a larger run. No broad parameter sweep is planned.

## Result

The intervention completed all 3,000 updates. The comparison command confirmed equal configurations except for the conditioning architecture, identical source lists and sampler cursor, and identical evaluation selections, edits, judge, and seed protocol. The control was reevaluated with the corrected whole-split caption rotation. Both final checkpoints and all evaluation artifacts are preserved in the [saved experiment](../checkpoints/conditioning-pilot-dual-attention-step3000/README.md).

| Measurement | 8×8 control | 16×16 + 8×8 intervention |
| --- | ---: | ---: |
| Parameters | 413,635 | 430,403 |
| Training data/update seconds | 543.81 | 579.69 |
| Training process peak RSS, MiB | 357.22 | 359.81 |
| Validation sampling seconds/image, 128 samples | 0.240 | 0.306 |
| Final validation noise MSE | 0.024740 | 0.024181 |
| Shuffled/correct validation MSE ratio | 0.99975 | 1.00893 |
| Original requested color matches, judged | 10/64 | 11/64 |
| Shape edit reaches target, judged | 0/32 | 1/32 |
| Shape edit changes predicted class | 0/32 | 0/32 |
| Shape response + target + color-retention joint gate | 0/32 | 0/32 |
| Color edit reaches target, judged | 3/32 | 12/32 |
| Color edit changes predicted class | 0/32 | 2/32 |
| Mean shape-edit pixel RMSE | 0.00248 | 0.00626 |
| Mean color-edit pixel RMSE | 0.00608 | 0.01070 |
| Mean seed-change pixel RMSE | 0.16166 | 0.15829 |

The extra layer adds 16,768 parameters (4.1%) and the observed training data/update time is 6.6% greater. Validation noise MSE is 2.3% lower. The timings come from different runs on the same CPU and environment; host load can affect them, so they are descriptive rather than a controlled hardware benchmark.

Pixel sensitivity to shape edits increases about 2.5-fold, but it remains small compared with changing the seed. No shape edit changes the judge's predicted class. The intervention's one target match occurs without a class change and is not evidence of shape control. The better color-edit target-match count also exceeds its two color-class changes, so most target matches occur with the same prediction already present. The original requested-color match count remains low.

The independent judge has 98.44% color accuracy and 69.53% shape accuracy on the 128 real pilot validation images. Its generated-image decisions are diagnostics, not ground truth. The nearly unit shuffled/correct ratio is a separate indication that the validation denoising objective depends little on the correct caption. No calibrated visual exact-shape accuracy is assigned.

**The intervention fails every numerical part of the predefined gate.** The evidence does not justify another full-split run with this architecture under the current full-caption configuration. The result is limited to this 3,000-step, one-seed pilot; it does not establish that additional attention can never help. Intermediate or validation-best checkpoints were not substituted for the final-step comparison.

The four comparison sheets preserve all 32 same-seed shape pairs for both models. They show mostly stable faces within each edit pair and changes between the two independently trained models. A change between models is not itself prompt control. The full tensors retain all original seed-one samples and color edits.
