# Attribute judge: validation audit

This audit uses the fixed epoch-10 attribute judge and all 969 real validation images. It does not retrain or select a checkpoint, and it reads no ordinary-test or compositional-OOD images. The validation set was already used to select the judge, so these scores are development diagnostics rather than an independent final estimate.

```sh
.venv/bin/python -m avatar_diffusion.evaluate_probe
```

The command writes per-image predictions, confusion matrices, per-class recall, and checkpoint/manifest/source hashes to `data/runs/attribute-probe-validation/metrics.json`. A [saved summary](attribute-probe-validation-metrics.json) preserves the matrices and hashes. Rows in each confusion matrix are actual metadata classes; columns are predicted classes. Macro recall averages recalls over classes with validation support; absent classes have null recall.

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

The next step is to inspect fixed validation examples from the largest confusion cells and define a visual scoring protocol for paired shape edits. Judge improvements should be checked on validation; final test/OOD evaluation should follow a fixed model choice.
