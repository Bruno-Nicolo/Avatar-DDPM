# Full-caption DDPM: 512 stratified train images, 8,000 updates

This candidate improves paired face-color edits but worsens validation KID. It
fails both the complete semantic gate and the image-quality gate. The demo keeps
`checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt`.

The generator is unchanged: 413,827 parameters, 32×32 RGB pixels, 100 diffusion
steps, noise prediction, a trainable text encoder with 82-token capacity, and
cross-attention at 8×8. There is no CFG, partial-caption augmentation, pretrained
generator, or pretrained text encoder.

## Training selection and budget

`selection.json` freezes 512 distinct train IDs, selected with seed 42 from the
7,757-image train split. All 75 observed face color/shape pairs are covered with
6–7 images each; the 128-image sorted control covers 62 pairs. Colors have 42–48
examples each and shapes 70–75. Only train CSV metadata informs selection. It is
not a stratification across all 18 attributes: 109 of 111 hair categories are
represented, and all values of the other attributes occur.

Training starts from the same initialization as the control: seed 42, AdamW
2e-4, batch 16, full captions, the same 128 validation IDs and vocabulary. Both
models receive 8,000 optimizer updates and 128,000 examples; the candidate sees
250 epochs versus the control's 1,000. Only `train_count` and
`train_source_sha256` differ in their training configs. The experiment changes
sample count and stratification together, so their individual effects cannot be
separated. The frozen protocol is `experiment.json`; source and coverage audits
are in `selection-audit.json`.

## Paired validation results

Conditioning uses the same 16 validation prompts, eight seeds per prompt, frozen
independent attribute probe, and actual original/edited captions for both models.
The edit-reference wrapper uses control training pairs, all also present in the
candidate, so increased pair coverage cannot change the evaluation requests.

| Metric | 128-image control | 512 stratified |
|---|---:|---:|
| Correct color edits | 12.50% | 29.69% |
| Correct shape edits | 2.34% | 0.78% |
| Shape preserved during color edit | 60.16% | 69.53% |
| Color preserved during shape edit | 85.16% | 81.25% |
| Original color accuracy | 22.66% | 27.34% |
| Original shape accuracy | 11.72% | 13.28% |
| Seed-change image RMSE | 0.07726 | 0.12364 |
| Validation noise MSE | 0.01887 | 0.01769 |
| KID subset mean, lower is better | 0.06922 | 0.10465 |

The paired color-edit gain is +17.19 percentage points, 95% prompt-bootstrap
interval [+3.11, +32.05]. This passes the primary improvement gate. The complete
semantic gate fails: shape-edit non-inferiority, unedited-attribute preservation,
and original-prompt accuracy are not established within the predefined margins.
These failures do not demonstrate significant degradation of each metric; the
corresponding intervals include zero. Diversity and parameter-count gates pass.

Quality uses the existing fixed 512-prompt validation panel and torch-fidelity
Inception weights solely as an external metric. Full-panel KID changes from
0.06859 to 0.10468: delta +0.03610, paired 95% interval [+0.02957, +0.04350].
This exceeds the predeclared +0.01 quality non-inferiority margin. The subset
standard deviation is 0.00655; it is not a confidence interval. See
`quality-metrics.json` and the tracked comparison under
`experiments/results/stratified-512-quality-comparison.json`.

`comparison.png` shows the same four fixed validation prompts and seeds
20042–20045, control above candidate. It is an example grid, not a blind human
assessment. All 128 conditioning rows are in `conditioning-metrics.json`.

One training seed is evaluated. Bootstrap intervals describe prompt-panel
variability, not variation between training runs. The shape probe has documented
photometric sensitivity. No test or compositional-OOD evaluation is used for
selection. Greater data coverage improves color control here, but 8,000 updates
on this larger subset do not improve the combined quality/control objective.

## Reproduce and inspect

Training command and selection algorithm are documented in `experiments/README.md`.
Evaluate conditioning with the frozen control edit targets:

```sh
.venv/bin/python -m experiments.compare_selection evaluate \
  --control checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt \
  --checkpoint checkpoints/conditional-stratified-512-32x32-step8000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/stratified-512-saved-conditioning

.venv/bin/python -m avatar_diffusion.evaluate_quality \
  --checkpoint checkpoints/conditional-stratified-512-32x32-step8000/checkpoint.pt \
  --inception-weights data/cache/metrics/weights-inception-2015-12-05-6726825d.pth \
  --output data/runs/stratified-512-saved-quality
```

Standard prompt sampling uses `avatar_diffusion.sample_conditional`. The saved
82-token maximum-length prompt was generated successfully with finite output;
see `longest-prompt.json` and `longest-prompt.png`.

`checkpoint.pt` contains model, optimizer, RNG and sampler state at step 8,000.
Its SHA-256 is
`124b2a795547f98a0efe526353a60207bfaf02bf43042c71b07caddb00ef70ee`.
`SHA256SUMS` covers this bundle. `decision.json` records the acceptance result.
