# 512 images at 1,000 exposures: 32,000 updates

Continuing the same full-caption DDPM from 16k to 32k improves validation image
quality and face-color conditioning substantially. This is the lowest KID measured
in this experiment series. Shape control remains weak and seed diversity falls;
the frozen preservation and diversity criteria fail. The user subsequently
selected this checkpoint for the demo, prioritizing quality and color control
and considering seed diversity secondary. Historical acceptance decisions
remain failed; attribute control and preservation are the next priority.

## Training and integrity

Batch 16 × 32,000 updates = 512,000 examples = 1,000 full epochs on the same
512 train images. This matches the demo's mean per-image exposure, requiring four
times the demo's updates and total examples. It is not a matched-compute experiment.
The 16k-to-32k comparison isolates additional duration; the demo comparison also
changes the training data. The final 32k checkpoint was selected before training.

Model, optimizer, RNG and sampler resume exactly from the canonical 16k checkpoint.
Architecture, learning rate, complete canonical captions and inference stay the
same. There are 413,827 parameters, 100 diffusion steps and an 82-token text encoder.
There is no AdaGN, caption shuffling, CFG or inference-time prompt rewriting.
The first 16,000 losses and prior validations match the source exactly. At 18k,
weights and the full loss history reproduce the previous canonical run bit for bit.
Additional CPU training takes 3,135.52 seconds. Final validation noise MSE is
0.01249058 versus 0.01282385 at 16k. The complete 82-token prompt samples finite
output through the standard loader. All 512 stored probe predictions and the
first original generation reproduce exactly; 112 project tests pass.

## Fixed validation results

| Metric | Demo 128/8k | 512/16k | 512/32k |
|---|---:|---:|---:|
| Mean exposures per training image | 1,000 | 500 | 1,000 |
| KID subset mean ↓ | 0.06922 | 0.03294 | **0.01642** |
| Correct color edits | 12.50% | 35.16% | **68.75%** |
| Correct shape edits | 2.34% | 5.47% | 6.25% |
| Shape preserved during color edit | 60.16% | 53.13% | 55.47% |
| Color preserved during shape edit | 85.16% | 92.19% | 86.72% |
| Original color accuracy | 22.66% | 42.19% | **64.84%** |
| Original shape accuracy | 11.72% | 22.66% | 21.88% |
| Seed-change image RMSE | 0.07726 | 0.09765 | **0.05386** |

Quality uses 512 fixed validation prompts and identical generation seeds and
Inception features. Full-panel KID is 0.01567351. Its paired difference against
16k is −0.01663161, 95% interval [−0.02040213, −0.01356592]; against the demo it is
−0.05291501 [−0.05920817, −0.04789147]. The improvement is established on this
panel. Subset standard deviation 0.00325365 is not a confidence interval.

The semantic panel uses 16 validation prompts × eight seeds with identical
actual edit captions and the frozen independent probe. Color-edit gain against
16k is +33.59 percentage points [20.31, 46.09]; original-color gain is +22.66 points
[6.25, 39.06]. Against the demo, color-edit gain is +56.25 points [35.94, 74.22].
Thus more training improves both measured image quality and face-color control.

The complete duration decision fails semantic-edit, preservation and original-
accuracy non-inferiority plus seed-diversity retention. A failed non-inferiority
bound does not by itself prove a regression. Seed RMSE, however, falls from
0.09765 to 0.05386 (55.15% retained); its paired difference interval is entirely
negative. Against the demo, quality, color gain and original accuracy pass, but
preservation and seed-diversity criteria fail (69.71% of demo RMSE retained).
Neither predeclared decision passes. The subsequent explicit user selection
for the demo accepts this tradeoff and does not change either experiment result.

Assistant review covers all 32 fixed cases at seeds 0/1, comparing demo, 16k and
32k. Contours are generally clearer and color responses stronger at 32k. Shape
edits often have little geometric effect, hair can change during face-color edits,
and seed pairs are more alike. See `visual-review.json` and eight complete sheets.
This is exploratory assistant review, not blind human validation. The shape probe
has documented color sensitivity. One training seed and reused validation panels
limit generalization claims; test/OOD data were not used.

## Reproduce

The training command and prospective criteria are in `experiments/README.md` and
`experiment.json`. Evaluate this final checkpoint with the unchanged tools:

```sh
.venv/bin/python -m experiments.compare_selection evaluate \
  --control checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt \
  --checkpoint checkpoints/conditional-stratified-512-32x32-step32000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/stratified-512-32000-saved-conditioning

.venv/bin/python -m avatar_diffusion.evaluate_quality \
  --checkpoint checkpoints/conditional-stratified-512-32x32-step32000/checkpoint.pt \
  --inception-weights data/cache/metrics/weights-inception-2015-12-05-6726825d.pth \
  --output data/runs/stratified-512-32000-saved-quality --count 512
```

The bundle preserves weights, optimizer/RNG/sampler state, full history, selection,
protocol, semantic/quality raw samples and features, decisions, runtime checks,
control reports/features/samples and visual review. `SHA256SUMS` verifies all files.
The final checkpoint SHA-256 is
`3997d476594b600d645364e67b5e63ce67cb3c4cc403306a8249a5d8293b180e`.
