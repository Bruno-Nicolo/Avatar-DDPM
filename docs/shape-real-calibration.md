# Real-image calibration of visual shape scoring

This check measures whether the same single AI reviewer can assign the seven face-shape classes to real images at 32×32. It uses 21 validation images, three per class, and the existing three training references per class. The real validation images shown in the preceding visual inspections are excluded. Selection uses seed 42, then shuffles the examples under anonymous IDs `r00`–`r20`. No test or OOD source is used.

```sh
.venv/bin/python -m avatar_diffusion.prepare_shape_calibration
```

The command saves the selected IDs and source hashes before rendering the anonymous sheet. The reviewer inspects only the anonymous 32×32 sheet and labelled training references, then records one class or `null` per ID before reading the validation labels. The saved [artifact](../checkpoints/shape-real-calibration/README.md) contains the selection, references, anonymous sheet, review, and scores.

## Result

| Outcome | Examples |
| --- | ---: |
| Correct class assigned | 1 |
| Incorrect class assigned | 6 |
| Unjudgeable / no class assigned | 14 |
| Total | 21 |

The reviewer assigned a class to 33.33% of the examples. Accuracy on those seven judged examples was 14.29%; the confirmed-correct fraction over all 21 examples was 4.76%. Abstentions remain separate from incorrect judgments. These small-sample values describe this inspection, not a population estimate.

The reviewer was Codex (AI, one reviewer), familiar with the project and previous results. Labels were hidden from the inspection sheet, but this is not an independent blinded human study. All judgments were saved before the scoring command read the true classes. Scores can be reproduced with:

```sh
.venv/bin/python -m avatar_diffusion.prepare_shape_calibration \
  --review checkpoints/shape-real-calibration/review.json
```

The command checks the review's selection and sheet hashes, requires every selected ID exactly once, and keeps null judgments in a separate confusion-matrix column. It does not regenerate subjective judgments.

## What this changes

This calibration does **not** support using the current single-AI visual review as a seven-class shape-correctness metric. It does not establish that real shapes are inherently indistinguishable at 32×32. The independently trained classifier reaches 72.65% over the full real validation set, so the weak visual review cannot be attributed to resolution alone. The classifier's generated-image and OOD limitations still apply.

The previous generated-pair inspection remains an explicitly subjective observation of small visible response. It cannot provide a calibrated exact-shape success rate. It also has not been calibrated for detecting changes: class identification and detection of a contour change are separate tasks.

Keep the existing prompt-and-seed selection for a future model comparison. Use paired pixel sensitivity and the attribute judge as separate diagnostics, with their limitations stated. A human review or a better calibrated reference procedure is needed before presenting visual target-match rates as evidence of semantic correctness. No model was changed or retrained in this step.
