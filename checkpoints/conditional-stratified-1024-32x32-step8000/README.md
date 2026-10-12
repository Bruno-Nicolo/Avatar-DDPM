# Conditional DDPM: 1,024 stratified images, 8k updates

Training completes, but the final model fails the predeclared demo acceptance.
The demo remains on `conditional-pilot-128-32x32-step8000`. The new weights are
saved for reproducible experiments, not selected automatically for inference.

The unchanged 413,827-parameter model starts from scratch with seed42 and full
18-clause canonical captions. It receives 8,000 AdamW updates, batch16, 128,000
examples and 125 epochs on the frozen 1,024 train images. No AdaGN, experimental
decoder attention, caption permutation, CFG or inference prompt rewrite is used.
Training takes 1,578.61 seconds on CPU; final fixed validation noise MSE is
0.01678684. Only final weights are selected, independent of best-validation files.

| Validation measure | Demo 128/8k | Historical 512/8k | New 1024/8k |
| --- | ---: | ---: | ---: |
| KID subset mean, lower is better | 0.06922 | 0.10465 | 0.10665 |
| Successful color edit | 12.50% | 29.69% | 29.69% |
| Successful shape edit | 2.34% | 0.78% | 0.78% |
| Shape preserved during color edit | 60.16% | 69.53% | 69.53% |
| Color preserved during shape edit | 85.16% | 81.25% | 95.31% |
| Original color accuracy | 22.66% | 27.34% | 24.22% |
| Original shape accuracy | 11.72% | 13.28% | 17.97% |
| Seed-change RGB RMSE | 0.07726 | 0.12364 | 0.12965 |

Semantic percentages use the existing independent classifier on 16 validation
prompts × eight seeds; its shape predictions are sensitive to photometric changes.
KID uses the frozen 512-prompt validation panel and official Inception weights.

The demo comparison fails color-gain confidence: +17.19 points with paired
prompt-bootstrap interval [−5.47,+39.08]. Shape-edit non-regression also fails
(lower bound −5.47 points versus the −5-point margin), as does original-color
accuracy non-regression. Both unedited-attribute preservation gates, diversity
and parameter count pass. Full-panel KID difference is +0.037446
[+0.030202,+0.045680], above the allowed +0.01 upper-bound margin. See
[decision.json](decision.json); thresholds are unchanged.

The descriptive matched-update comparison against 512/8k finds equal color/shape
edit success and better color preservation during shape edits (+14.06 points,
interval [+4.69,+24.22]). Full-panel KID difference is +0.001350
[−0.004083,+0.007088], so no quality improvement or worsening is established on
that panel. More images at the same update budget halve exposures per image
(125 versus250); this experiment does not rule out a different training budget.

Assistant review covers all 32 predeclared seed0/1 cases in eight sheets. Some
high-contrast color edits are evident, while many subtle light-color requests
and shape edits are ignored. Candidate contours remain soft in several cases.
This is exploratory labeled review, not human validation; it does not override
the frozen gates. See [visual-review.json](visual-review.json).

The standard checkpoint includes optimizer, history and RNG state. Configuration
differs from 512/8k only in training count/fingerprint. Initial validation MSE and
final Python/NumPy/Torch/training-generator states match exactly. All 112 tests
pass. The standard loader generates a finite image with the full 82-token prompt;
the first evaluation sample and all 512 stored classifier predictions reproduce
exactly. No test/OOD metadata or images are read.

This bundle includes selection, prospective protocol, runtime audit, checkpoint,
histories, candidate/control evaluation tensors and quality features, comparisons,
periodic final sample grid and complete visual review. `SHA256SUMS` binds files.
The [training command](../../experiments/README.md#1024-image-training-protocol)
reproduces this run using a fresh output directory. A single training seed and
repeated validation panels limit general conclusions. Dataset expansion alone
has not resolved independent prompt conditioning at this budget.
