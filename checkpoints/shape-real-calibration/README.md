# Real-image calibration for visual face-shape scoring

This artifact contains 21 real validation images (three per metadata shape), selected with seed 42 and shuffled under anonymous IDs. Validation images displayed in the earlier shape inspections are excluded. The 21 labelled references are copied from the fixed training-only reference selection. No test or OOD image is used.

```sh
.venv/bin/python -m avatar_diffusion.prepare_shape_calibration \
  --review checkpoints/shape-real-calibration/review.json
```

The command reproduces the selection, anonymous sheet, and references under `data/runs/shape-real-calibration/`, checks the saved review's hashes, and calculates the scores. It does not create new subjective judgments. Every selected image has one integer shape label or an explicit null abstention in the review. Source image and CSV hashes are recorded in the selection.

The reviewer is Codex (single AI reviewer). Judgments were recorded from the anonymous 32×32 sheet and training references before reading the selected validation labels. This is not an independent blinded human study. Result: one correct class, six incorrect classes, and 14 unjudgeable examples; coverage 7/21, accuracy on judged examples 1/7, and confirmed-correct fraction over all examples 1/21. This small check does not support the current visual review as a seven-class correctness metric. It does not show that the image resolution makes classification impossible.

`selection.json` records IDs, true metadata labels, references and hashes. `blind.png` shows anonymous validation examples. `references.png` shows labelled training references. `review.json` records the reviewer, judgments, notes and inspection hashes. `scores.json` includes the confusion matrix with a separate abstention column. `SHA256SUMS` covers all files except itself.

See the [calibration report](../../docs/shape-real-calibration.md) for interpretation and the effect on earlier generated-shape judgments.
