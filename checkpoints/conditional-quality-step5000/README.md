# Full-split DDPM quality evaluation

This snapshot preserves the [KID and seed-diversity protocol](../../docs/quality-evaluation.md) for the existing [unconditional](../unconditional-32x32-step5000/README.md) and [conditional](../conditional-full-32x32-step5000/README.md) 5,000-step models. The PNG grids show the first 16 real/generated pairs in each KID selection and 16 prompts sampled at eight seeds for diversity. All metrics JSON files contain model hashes and selected source IDs; the matching selection JSON files allow the commands in the protocol to be rerun.

The ordinary-test KID is 0.17924 for the unconditional model and 0.17167 for the conditional model. Conditional compositional-OOD KID is 0.17805. Each compares 256 generated and 256 real 32×32 RGB images using 50 KID subsets of size 100. The ordinary test and OOD selections omit the 64 source IDs already used for exploratory prompt checks. The pretrained Inception feature extractor is used only for evaluation, not for avatar training or conditioning.

The same-prompt mean pairwise pixel RMSE across eight seeds is 0.11235 for 16 fresh ordinary-test prompts. The grids show visible seed variation and substantial reuse of face and hair patterns across prompts. Image-distribution similarity does not establish prompt control; the paired text-edit evaluation remains separate.

`SHA256SUMS` covers every other file here. Generated and real PNG directories remain under ignored `data/runs/` rather than being duplicated in Git. They can be regenerated from the saved selections and model checkpoints.
