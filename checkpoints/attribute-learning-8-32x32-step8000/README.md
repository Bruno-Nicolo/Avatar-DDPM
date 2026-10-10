# Eight-target attribute acquisition diagnostic

Neither network passes the prospective acquisition test. These are diagnostic
memorization networks, not demo candidates. Inference uses each requested full
prompt unchanged. No canonicalizer or production-model change is introduced.

Both standard 413,827-parameter networks start from identical weights and receive
8,000 updates, batch eight, 64,000 examples. Training IDs, complete configuration,
first canonical batch and final RNG/sampler states match exactly. The canonical
arm uses original clause order. The mixed arm keeps it half the time and otherwise
permutes all 18 clauses. Only final checkpoints are evaluated.

| Training | Requested order | Nearest target | Accepted target | Color wrong/correct MSE | Shape wrong/correct MSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Canonical | Canonical | 100% | 100% | 1.113 | 2.520 |
| Canonical | Reverse | 32.81% | 3.13% | 1.025 | 1.066 |
| Canonical | Shuffle | 37.50% | 1.56% | 1.016 | 1.123 |
| Mixed | Canonical | 90.63% | 85.94% | 1.001 | 1.013 |
| Mixed | Reverse | 85.94% | 78.13% | 1.002 | 1.025 |
| Mixed | Shuffle | 81.25% | 70.31% | 1.002 | 1.014 |

Reconstruction requires >=95% nearest, >=90% accepted, and >=6/8 accepted seeds
for every target. Each contradicted field requires MSE ratio >=1.25 and increased
error on >=6/8 targets. All checks must pass in all three orders. Only canonical
training/canonical inference passes reconstruction; its color-use check fails.
Its passing shape-dependence check does not establish correct independent edits.
The mixed arm improves reconstruction with reordered prompts but fails every
attribute-use check and the declared reconstruction criteria.

The frozen secondary classifier correctly recognizes color and shape on all eight
real targets. On canonical inference, its requested color-edit success is 0/16
for both arms; shape-edit success is 2/16 for canonical and 0/16 for mixed.
These are classifier predictions, not ground-truth edited-image comparisons.
The complete exploratory assistant review is in [visual-review.json](visual-review.json).
It covers all six sheets: eight targets × two seeds × three orders × two arms.
Color edits often leave the image nearly unchanged. Some canonical shape edits
change hairstyles and identity; mixed edits usually leave geometry unchanged.

This demonstrates successful full-caption reconstruction under one training
condition, alongside insufficient evidence of independent attribute acquisition
at this budget. It does not establish an architectural impossibility, nor prove
that the full 512-image model uses the same shortcuts. The eight images vary in
other attributes and provide no exact one-field counterfactual pairs. Learning
identity from those other attributes is a plausible explanation, not a measured
causal conclusion. A targeted next experiment should use verified matched image
pairs differing in one field, with full truthful prompts and explicit data
provenance, before adding layers or extending this training automatically.

Each arm contains a standard resumable checkpoint, training history/configuration,
initial-state audit, and all evaluation tensors, prompts, metrics and sheets.
Shared selection/protocol, runtime checks and decision are included. The source
hashes in the protocol bind the evaluator and training implementation. Regenerate
using the commands in [experiments/README.md](../../experiments/README.md).

All 102 unittest checks pass. Both standard loaders produce finite outputs for
the full 82-token maximum prompt. No test/OOD split is read and no tiny-set KID,
distributional quality improvement or diversity improvement is claimed. The demo
remains explicitly on `conditional-pilot-128-32x32-step8000`.
