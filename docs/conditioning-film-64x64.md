# Matched multiscale FiLM pilot at 64×64

This experiment tests whether the existing multiscale FiLM conditioning improves the weak text control of the width-64, 128-image pilot. It retains quarter-resolution cross-attention and adds text-derived scale/shift modulation at full and half-resolution residual blocks. No new architecture implementation or dependency is added.

## Fixed protocol

Train the intervention from scratch for exactly 4,000 updates on the same 128 training and 32 validation IDs, 64×64 preprocessing, main-training vocabulary, full captions, seed 42, batch size four, AdamW 2e-4, 100 diffusion steps and CPU settings. The sole configuration change is `conditioning`: attention-only versus multiscale FiLM. The control is the archived final 4,000-update attention-only checkpoint; it was trained in two exactly resumed segments. It is not resumed into the changed architecture.

All common initial weights and an initial forward output are tensor-identical. The FiLM scale/shift projections start at zero, so the extra conditioning initially leaves the baseline function unchanged. Parameter count changes from 1,286,915 to 1,328,515 (+41,600, about 3.2%). Independent seeded training-noise generation and deterministic epoch ordering isolate the intervention from extra initialization draws. Initial validation MSE is identical at 1.040819.

The protocol fixes control checkpoint/metric hashes before training. At the endpoint, comparison rejects any configuration difference other than conditioning, differing source IDs, batch-size history, sampler cursor, update/example count or final training-noise generator state. Neither intermediate checkpoints nor favorable seeds are substituted. The intervention stops at 4,000 even if results are poor.

Evaluate correct/cycled-caption noise MSE on all 128 train and 32 validation images. Reuse the first eight sorted train/validation prompts and seeds 0–1. Reuse the exact eight validation single-attribute color/shape edits. Preserve all 32 original pilot tensors and 48 edited-triplet tensors; validation originals are shared between them, for 64 unique samples. Show every original and edit beside the corresponding control sample. No test/OOD pixels, KID or uncalibrated attribute judge are used; pixel response is not semantic accuracy.

This is a single-seed conditioning intervention on a small subset. It is not a full-split result or a guaranteed fix. Earlier FiLM results at 32×32 with other caption/data conditions did not establish shape control, so this trial is evaluated independently rather than assuming success.

## Results

Both runs end at 4,000 updates, 16,000 examples and sampler epoch 125 with no partially consumed batch. Configuration, IDs, batch-size history and final training-noise generator state match; only conditioning differs. The FiLM run takes 902.53 seconds of training and peaks at 524.63 MiB. The control takes 999.87 seconds cumulatively over two resumed segments and peaks at 585.22 MiB. These timings are observations from local runs, not a controlled speed benchmark.

| Measurement | Attention-only control | Multiscale FiLM |
| --- | ---: | ---: |
| Train correct-caption noise MSE | 0.01608600 | 0.01627850 |
| Train cycled-caption noise MSE | 0.01649246 | 0.01649375 |
| Train cycled/correct ratio | 1.025268 | 1.013223 |
| Validation correct-caption noise MSE | 0.02063681 | 0.02033278 |
| Validation cycled-caption noise MSE | 0.02123969 | 0.02094189 |
| Validation cycled/correct ratio | 1.029214 | 1.029958 |
| Color-edit RGB RMSE, 16 pairs | 0.015821 | 0.005006 |
| Shape-edit RGB RMSE, 16 pairs | 0.007043 | 0.009120 |
| Original-caption seed-change RGB RMSE | 0.296643 | 0.312749 |
| Fixed-target color/original noise-MSE ratio | 1.002684 | 1.000404 |
| Fixed-target shape/original noise-MSE ratio | 1.000667 | 1.000602 |

Caption effects use all 128 training and 32 validation targets with fixed corruptions. Single-attribute noise ratios use the eight fixed validation targets at timesteps 10, 30, 50, 70 and 90, with one shared noise tensor. Their absolute MSE values and per-pair pixel distances are preserved in the artifact.

Validation MSE improves by about 1.5%, while training MSE is about 1.2% higher. The validation cycled-caption effect remains near 3%; the training effect falls from about 2.5% to 1.3%. Color-edit pixel response decreases by about 68%, and shape-edit response increases by about 29%. These changes do not measure whether a requested color or shape appears. Seed changes remain much larger than either attribute edit.

Inspection of all four original comparison grids and all four edited comparison grids finds poorly readable, irregular face-like blobs in both models. Outputs with the same seed remain similar across many different captions; changes in hair-like color patches are more noticeable than distinct, requested face shapes. FiLM changes the appearance, but the complete grids do not support a useful improvement in image quality or semantic color/shape control. No numerical semantic acceptance rate is assigned.

## Decision and next step

Do not promote FiLM or extend this run automatically. Keep the negative result and both final checkpoints. This experiment tests one conditioning intervention under one small-data, single-seed budget; it does not show that FiLM can never work or that conditioning is the only limitation.

Before changing conditioning again or scaling to the full dataset, a small unconditional control at 64×64 on the same 128 images would help assess generation quality under a simpler learning task. Keep width, schedule, optimizer, seed and update budget fixed, and inspect every predefined sample. The [unconditional control](unconditional-control-64x64.md) has now completed at 4,000 updates. Its sixteen distinct fixed seeds also produce poor images, so removing the text task does not resolve generation quality under this budget. It assesses generation, not semantic prompt accuracy.

## Verification and artifacts

The 49-test suite passes. Selected source fingerprints match the checkpoint. All saved sample shapes and values are finite, and the 16 validation originals are tensor-identical in the pilot and edit arrays. Every edit pixel distance is recomputed exactly from saved tensors. One training original and one shape-edited generation reproduce tensor-exactly; all eight comparison PNGs regenerate byte-exactly. Matching guards reject deliberately altered protocol fields. Complete artifact checksums are recorded in `SHA256SUMS`.

The [artifact](../checkpoints/conditional-64x64-128-film-step4000/README.md) contains the prospective protocol, final training state, 64 unique generated samples, all comparisons, complete metrics and reproducible evaluation code.

![All first four validation comparisons](../checkpoints/conditional-64x64-128-film-step4000/comparison-validation-00-03.png)
![All first four isolated edits at seed zero](../checkpoints/conditional-64x64-128-film-step4000/comparison-edits-seed0-00-03.png)
