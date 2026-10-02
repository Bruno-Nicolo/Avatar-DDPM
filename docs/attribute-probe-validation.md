# Attribute judge: validation audit

This audit uses the fixed epoch-10 attribute judge and all 969 real validation images. It does not retrain or select a checkpoint, and it reads no ordinary-test or compositional-OOD images. The validation set was already used to select the judge, so these scores are development diagnostics rather than an independent final estimate.

```sh
.venv/bin/python -m avatar_diffusion.evaluate_probe
```

The command writes per-image predictions, confusion matrices, per-class recall, and checkpoint/manifest/source hashes to `data/runs/attribute-probe-validation/metrics.json`, with an inspection sheet at `metrics.png`. A [saved summary](attribute-probe-validation-metrics.json) preserves the matrices, hashes, and inspection IDs. Rows in each confusion matrix are actual metadata classes; columns are predicted classes. Macro recall averages recalls over classes with validation support; absent classes have null recall.

## Results

Color accuracy is 98.66%; shape accuracy is 72.65%, reproducing the checkpoint’s saved validation scores. Shape macro recall is 73.20%.

| Shape index | Project description | Validation examples | Recall |
| --- | --- | ---: | ---: |
| 0 | a pointed face | 134 | 88.06% |
| 1 | an oval face | 135 | 74.81% |
| 2 | a narrow face | 139 | 74.10% |
| 3 | a rounded oval face | 151 | 54.30% |
| 4 | an angular face | 129 | 93.80% |
| 5 | a round face | 141 | 74.47% |
| 6 | a broad face | 140 | 52.86% |

Largest off-diagonal confusion counts:

| Actual shape | Predicted shape | Examples |
| --- | --- | ---: |
| 3: a rounded oval face | 1: an oval face | 43 |
| 6: a broad face | 5: a round face | 31 |
| 6: a broad face | 4: an angular face | 27 |
| 5: a round face | 4: an angular face | 17 |
| 2: a narrow face | 3: a rounded oval face | 15 |

Shapes 3 and 6 have the lowest recall, while shape 4 has the highest. The judge’s errors are therefore class dependent. A generated-shape target match can be misleading when a requested class is frequently predicted for other real shapes.

This audit identifies where to inspect real-image errors before revising the judge. It does not establish that hair or color causes those errors, and accuracy on real validation images does not establish accuracy on generated images. The existing [OOD evaluation](conditioning-evaluation.md) reports still weaker shape accuracy on the two held-out combinations.

## Visual inspection

![Shape errors and correctly judged controls](attribute-probe-validation-examples.png)

The five rows correspond to the largest confusion cells. Each row shows the first two erroneous examples in filename order, followed by one correctly judged real validation example of the actual class and one of the predicted class. This deterministic selection is illustrative, not a random estimate of all error causes. Missing controls are shown explicitly.

For each error, the source is resized to 96×96 with Lanczos and compared with the judge's 32×32 input enlarged with nearest-neighbor interpolation. Controls show source detail at 96×96. The audit JSON saves all selected filenames. It uses only validation sources.

In these examples, face-outline differences are subtle, the 32×32 inputs lose detail, and several jaw or cheek outlines are partly covered by hair or facial hair. The correctly judged controls also differ in hair, accessories, and color. This sheet therefore cannot isolate the cause of the classifier's mistakes or establish that its predictions rely on hair. The textual class descriptions are approximate project annotations; visual judgments should use several real class references rather than a description or one control alone.

## Protocol for a subsequent visual conditioning evaluation

Fix validation source IDs, attribute edits, and generation seeds before inspecting outputs, and retain every selected pair. Prepare a reference sheet with several real training examples per shape, selected deterministically. Test/OOD images must not supply development references.

For each pair, first score whether the face outline changed with the seed fixed, without displaying the requested shape or classifier prediction. Record `changed`, `unchanged`, or `unjudgeable`. Next reveal the original and edited prompts and score whether each shape matches its requested reference class: `match`, `mismatch`, or `unjudgeable`. Record color retention and hairstyle retention separately with the same three outcomes.

Report requested-shape matches and visible shape changes over all selected pairs, plus the unjudgeable count. Do not silently discard occluded or malformed faces. A visible change alone is not a target match. If the edited shape is unjudgeable, do not count it as a confirmed match. Multiple reviewers should score independently; report disagreements before any consensus discussion. A single-reviewer result must be identified as such.

The [visual baseline evaluation](shape-visual-validation.md) now applies this protocol to 14 generated pairs from the fixed full-split conditional model, with one AI reviewer and explicit unjudgeable outcomes. Judge improvements should be checked on validation; final test/OOD evaluation should follow a fixed model choice.
