# Complete-clause order: matched 512-image continuations to 18k

The proposed augmentation reduces order sensitivity but worsens canonical color
control and validation KID. It fails the predeclared pilot and is not promoted.
The demo retains `conditional-pilot-128-32x32-step8000`. Both final checkpoints
are preserved here for reproducibility; neither is selected by recency.

## Why this experiment ran

The frozen no-training diagnostic on the 512/16k checkpoint permutes all 18
complete attribute clauses, preserving all values and generation seeds. Mean
order-change RMSE is 0.13143 versus seed-change RMSE 0.09765. The lower paired
95% bound for order minus half seed RMSE is positive. Assistant inspection of
all 32 prespecified seed-0/1 cases finds clear changes in color, hair or glasses
in every case. These two predeclared diagnostic gates authorize the matched
training test. The evidence is in `experiments/results/caption-order-diagnostic`.
This demonstrates order dependence; it does not prove that position shortcuts
cause all independent-edit failures.

## Matched training

Both arms resume exactly the same 16k checkpoint, including optimizer, RNG and
sampler state. Each receives 2,000 updates and 32,000 additional examples from
the same 512 train images, reaching 18,000 updates and 288,000 examples (562.5
epochs). Training seed 42, batch 16, AdamW learning rate 2e-4, the 128 validation
IDs, full attribute values, 82-token vocabulary, 100-step diffusion schedule and
413,827 parameters are unchanged. There are no new layers or dependencies.

The canonical control uses the original clause order. The mixed candidate keeps
canonical order with probability 0.5, otherwise shuffling all 18 intact clauses.
A local step-based RNG changes no global Python/Torch RNG or training-noise RNG.
Validation and evaluation retain canonical captions. Final checkpoints are used;
intermediate loss minima do not select weights. `experiment.json` freezes the
protocol and sources before training.

Both checkpoints reproduce the source's first 16,000 loss entries exactly and
use the same image IDs/configuration. Their final training RNG states and sampler
positions match exactly. Extra CPU training takes approximately 355 seconds for
the control and 356 for the candidate; these costs are not a speed benchmark.
Standard loading and the maximum 82-token finite-output check pass for both.
See `runtime-checks.json` and the per-arm longest-prompt files.

## Fixed-panel results

Conditioning uses 16 validation prompts and seeds 0–7, with the original demo's
fixed edit-reference pairs. Order robustness evaluates both reversal and a fixed
shuffle on the same originals. KID uses the unchanged 512-prompt validation panel
and external Inception metric. No test/OOD examples inform selection.

| Metric | Canonical control | Mixed order |
|---|---:|---:|
| Order-change image RMSE, lower is better | 0.12154 | 0.07394 |
| Correct color edits | 35.16% | 18.75% |
| Correct shape edits | 7.81% | 3.91% |
| Shape preserved during color edit | 60.16% | 60.94% |
| Color preserved during shape edit | 96.88% | 94.53% |
| Original color accuracy | 42.19% | 21.88% |
| Original shape accuracy | 18.75% | 20.31% |
| Seed-change image RMSE | 0.08123 | 0.10096 |
| Validation noise MSE | 0.012588 | 0.012448 |
| KID subset mean, lower is better | 0.02446 | 0.03510 |

Order RMSE decreases 39.16%, with paired difference −0.04760 and 95% interval
[−0.06326, −0.03137]. Both permutations improve and the frozen 25% reduction
gate passes. This cannot compensate for the failed semantic and quality gates.

Color-edit success falls 16.41 percentage points, interval [−32.81, −0.78].
Original color accuracy falls 20.31 points, interval [−35.16, −6.23]. Semantic
edit, unedited-attribute and original-accuracy non-regression gates fail. These
failures include uncertain margins; not every failed gate proves degradation.
Diversity and parameter-count gates pass.

Full-panel KID worsens from 0.023774 to 0.034022: delta +0.010248, paired 95%
interval [+0.007810, +0.013033]. Its upper bound exceeds the frozen +0.01 margin.
The lower noise MSE therefore does not establish better image quality. Subset
KID standard deviations are not confidence intervals. Full comparisons and
acceptance checks are in the `caption-order-*.json` files.

## Visual review and demo decision

The assistant reviews all 32 prespecified seed-0/1 cases in both order and edit
panels. Labels are visible; this is exploratory assistant review, not blind human
validation. The order sheets show fewer large changes with mixed training, but
some hairstyle and color differences remain. The edit sheets show uneven color
responses: for example cases 15/16 remain dark when an edit requests peach skin.
The review does not rescue the candidate from the measured color regressions.
All sheets, exact cases and qualitative observations are under `visual-review`.

`comparison.png` shows the same four prompts/seeds for 16k, canonical 18k and
mixed 18k. It is an example grid, not a quality metric. Shape-probe predictions
remain photometrically sensitive; no claim of precise geometric correctness is
made. One training seed and reused validation panels limit generalization.

The canonical 18k control has a lower KID than 16k (0.02446 versus 0.03294), the
lowest measured among this series of 32x32 checkpoints. An additional check
against the demo applies the existing demo criteria, separately from the
predeclared mixed-order pilot. Full-panel KID improves by −0.044815, interval
[−0.050384, −0.039747], but the demo decision fails color-improvement confidence,
unedited-attribute preservation and original-accuracy margins. Its color-edit
point gain is +22.66 points but the lower confidence bound is zero. Shape
preservation has equal point estimates with interval [−17.97, +17.97] points;
original color gain has interval [−5.47, +43.75] points. These do not establish
all required non-regression/improvement margins. The demo remains unchanged.
The additional check does not rewrite any historical or prospective threshold.

## Reproduce

Training, diagnostic and evaluator commands are in `experiments/README.md`.
Standard sampling supports either `canonical/checkpoint.pt` or
`mixed/checkpoint.pt`; no custom model loader is required. The experiment trainer
accepts only the frozen 16k starting checkpoint for this matched pilot.

The command below reproduces the primary decision from preserved reports:

```sh
.venv/bin/python -m experiments.compare_caption_order \
  --control checkpoints/caption-order-512-32x32-step18000/canonical/conditioning-metrics.json \
  --candidate checkpoints/caption-order-512-32x32-step18000/mixed/conditioning-metrics.json \
  --control-config checkpoints/caption-order-512-32x32-step18000/canonical/config.json \
  --candidate-config checkpoints/caption-order-512-32x32-step18000/mixed/config.json \
  --control-order checkpoints/caption-order-512-32x32-step18000/canonical/order-metrics.json \
  --candidate-order checkpoints/caption-order-512-32x32-step18000/mixed/order-metrics.json \
  --quality-comparison checkpoints/caption-order-512-32x32-step18000/caption-order-quality-comparison.json \
  --output data/runs/caption-order-decision-rechecked.json
```

Checkpoint SHA-256:

- Canonical: `5399eee79f0d2d1c2d4f6f85b1f958572bdd0e80afc47ec782680b099f23fd7d`
- Mixed: `0658d310b3c2c12cb5eea65e6cdfd27f9372abadffe302c341b80671244dae65`

`SHA256SUMS` covers all files in this bundle. The candidate is retained as a
rejected experiment; no augmentation enters the production trainer or demo.
