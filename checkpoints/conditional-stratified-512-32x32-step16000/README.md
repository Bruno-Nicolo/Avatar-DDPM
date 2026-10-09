# Full-caption DDPM: 512 stratified images, 16,000 updates

Continuing the same model improves validation KID and original-prompt accuracy,
without adding parameters or changing the architecture. This is the lowest KID
measured so far, but independent editing still fails the frozen preservation
gate. The demo retains `conditional-pilot-128-32x32-step8000` under the agreed
quality/control criteria. `decision.json` records both failed acceptance decisions.

## Training and integrity

The 8,000-step stratified checkpoint is resumed with its model, optimizer, RNG
and sampler states. The same 512 train IDs, 128 validation IDs, full captions,
AdamW learning rate 2e-4, batch 16 and seed 42 are retained. The model has 413,827
parameters, 32×32 RGB output, 100 diffusion steps and an 82-token trainable text
encoder. No CFG, new layers or pretrained generator/text encoder are introduced.

The final checkpoint receives 16,000 updates and 256,000 examples (500 epochs).
The first 8,000 loss entries exactly match the source checkpoint. Additional CPU
training takes 1,556 seconds. The final validation noise MSE is 0.012824 versus
0.017688 at 8k. The final checkpoint is evaluated as specified prospectively;
the slightly lower validation loss at 15k is not used to select weights.
`experiment.json` freezes the protocol and source hashes before the run.

## Fixed validation panels

| Metric | Demo 128/8k | Stratified 512/8k | Stratified 512/16k |
|---|---:|---:|---:|
| KID subset mean, lower is better | 0.06922 | 0.10465 | 0.03294 |
| Correct color edits | 12.50% | 29.69% | 35.16% |
| Correct shape edits | 2.34% | 0.78% | 5.47% |
| Shape preserved during color edit | 60.16% | 69.53% | 53.13% |
| Color preserved during shape edit | 85.16% | 81.25% | 92.19% |
| Original color accuracy | 22.66% | 27.34% | 42.19% |
| Original shape accuracy | 11.72% | 13.28% | 22.66% |
| Seed-change image RMSE | 0.07726 | 0.12364 | 0.09765 |

Quality uses the unchanged 512-prompt validation panel and external Inception
metric. Full-panel KID is 0.032305. The paired difference against 512/8k is
−0.072379, 95% interval [−0.079324, −0.066364]; against the demo it is −0.036283,
interval [−0.042154, −0.030904]. These comparisons establish a panel-level quality
improvement. Subset KID standard deviation 0.003853 is not a confidence interval.

Conditioning uses the same 16 validation prompts, eight seeds and frozen probe.
The control's edit-reference pairs and actual captions are unchanged. Against
512/8k, shape preservation during color edits falls by 16.41 percentage points,
interval [−24.22, −7.81]. Color-edit non-inferiority is also not established:
the gain is 5.47 points with interval [−9.38, +19.53]. Seed RMSE retains 79.0% of
512/8k, below the frozen 80% threshold; it remains higher than the demo's value.
The duration decision therefore fails despite passing its primary KID gate.

Against the demo, color edits improve by 22.66 points, interval [+1.56, +42.19].
The only failed demo gate is unedited-attribute preservation: shape preservation
changes by −7.03 points, interval [−21.09, +5.47], so non-inferiority within five
points is not established. This interval does not prove a degradation against
the demo. Both prospective decisions must pass before promotion; neither does.

The shape probe has documented sensitivity to color. Its predictions do not
prove changes in actual geometry; no blind human geometry assessment was run.
One training seed is evaluated. Intervals describe prompt-panel variability,
not variability across training runs. Only the 512/8k comparison isolates training
duration; comparison against the demo also changes the training data. Test and
compositional-OOD data are not used for selection. Reused validation panels and
low shape-edit success limit claims of general prompt control.

`comparison.png` shows the same four prompts and seeds 20042–20045: demo,
512/8k, then 512/16k. This is an example grid, not a representative quality metric.
All conditioning rows and quality-panel IDs are saved in their metric files.

## Reproduce

Training and decision commands are documented in `experiments/README.md`.
Evaluate the saved weights using the original control edit targets:

```sh
.venv/bin/python -m experiments.compare_selection evaluate \
  --control checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt \
  --checkpoint checkpoints/conditional-stratified-512-32x32-step16000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/stratified-512-16000-saved-conditioning

.venv/bin/python -m avatar_diffusion.evaluate_quality \
  --checkpoint checkpoints/conditional-stratified-512-32x32-step16000/checkpoint.pt \
  --inception-weights data/cache/metrics/weights-inception-2015-12-05-6726825d.pth \
  --output data/runs/stratified-512-16000-saved-quality
```

Standard sampling uses `avatar_diffusion.sample_conditional`. The saved maximum
82-token prompt loads and generates finite output. This checks capacity and
numerical execution, not semantic generalization to arbitrary long prompts.
`checkpoint.pt` contains model, optimizer, RNG and sampler state at step 16,000.
Its SHA-256 is
`71aa9747458854921daf95ee765363194c88b51cc94e6693b701cadaf4b46d73`.
`SHA256SUMS` covers the complete bundle.
