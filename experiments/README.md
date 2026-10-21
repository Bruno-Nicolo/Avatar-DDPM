> Delivery cleanup: experimental Python runners and the development test suite
> have been removed. Commands below document historical runs and require their
> archived source environment. The pre-cleanup source tree is available at
> revision `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`; each experiment still requires its declared hashes.
> Results and protocols in `results/` are retained unchanged. The final pilot
> includes frozen tests and runners in
> `../checkpoints/generic-caption-conditioning-pilot/frozen-experiment.zip`.
> Use [the report scripts](../report/README.md) for the final reported evaluation.

> Historical experiment record. Commands and frozen hashes below refer to the
> SiLU implementation at commit `43e6995070623fc1f047941345a479920baae15a`.
> Reproduce those runs at that revision. New course-model training uses GELU;
> see [the course model notes](../docs/course-model.md). Original decisions and
> source hashes have not been updated to accept the refactored implementation.

# Focused caption experiment

This directory contains development experiments, separate from the demo and
production model. Experimental checkpoints are not promoted automatically.

## Fixed protocol (2026-10-09)

Compare the existing complete captions with eight major visible attributes:
face color, face shape, eye color, facial hair, glasses, frame color, hairstyle
and hair color. Omit frame color when glasses are absent and hair color for bald
avatars. Keep the original training-only vocabulary and maximum length in both
arms to give both models exactly the same initialization and parameter count.
This isolates caption content; vocabulary reduction is a separate future change.

Use the first 128 sorted train images and first 128 validation images for noise
MSE. This subset covers all 11 colors, seven face shapes and 12 glasses variants;
it is not a balanced sample. Full caption and visible-caption arms use the same
seed 42, base width 32, batch size 16, 100 diffusion steps, AdamW learning rate
2e-4 and 3,000 updates (48,000 training examples). Both start from scratch.
The independent judge uses its existing frozen checkpoint trained on the full
train split. No test/OOD images participate in this experiment.

Evaluate the final checkpoint from each arm, with 16 validation prompts selected
by seed 42 and eight generation seeds 0–7. Use the actual 128-image training
subset to choose alternate color–shape combinations. The source hash and caption
style in `experiment.json` must agree between training and evaluation.

Before looking at candidate scores, require all of:

- At least five percentage points of improvement in successful color edits,
  with the paired prompt-bootstrap 95% interval entirely above zero.
- The lower interval for shape-edit success and both preservation metrics must
  be at least −5 percentage points relative to control.
- The same non-regression margin applies to original color and shape accuracy.
- Mean pixel diversity across seed changes must remain at least 80% of control.
- No increase in model parameters.

Color is the primary endpoint because the judge is more reliable for color than
shape. Bootstrap 2,000 complete prompts with replacement, retaining all seeds
inside each prompt; seed 42 fixes the bootstrap draws. A failed pilot stops
promotion. A passed pilot authorizes full-split validation of the intervention,
not a claim that the demo or final image quality has already improved. Pixel
RMSE measures sensitivity/diversity and is not a quality metric.

## Commands

Run both styles with identical arguments, changing `full` to `visible` and the
output directory for the second arm:

```sh
.venv/bin/python -m experiments.caption_ablation train full \
  --conditional --images 128 --validation-images 128 --batch-size 16 \
  --steps 3000 --device cpu --threads 4 --eval-every 1000 \
  --checkpoint-every 1000 --log-every 250 --samples 4 \
  --output data/runs/caption-ablation-full

.venv/bin/python -m experiments.caption_ablation evaluate full \
  --checkpoint data/runs/caption-ablation-full/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --split validation --ordinary 16 --seeds 0 1 2 3 4 5 6 7 \
  --output data/runs/caption-ablation-full-evaluation

.venv/bin/python -m experiments.compare_ablation \
  data/runs/caption-ablation-full-evaluation/metrics.json \
  data/runs/caption-ablation-visible-evaluation/metrics.json \
  --caption-intervention --output data/runs/caption-ablation-comparison.json
```

Training and evaluation use new output directories; they do not overwrite
existing experiment protocols. `experiment.json` preserves the complete command
arguments and the experiment source hash. Checkpoint, manifest, judge and
sampling protocol hashes are preserved in evaluation results. Run times of
training arms that overlap on the same CPU cannot establish a speed improvement.
The comparison also requires matching training-configuration hashes, update
counts and examples seen; original-prompt accuracy must meet its non-regression
margin as well as the edit metrics.

## Caption result

The 3,000-update pilot did not pass the acceptance gate. The complete
[paired comparison](results/caption-comparison.json) and summaries for
[full](results/caption-full.json) and [visible](results/caption-visible.json)
captions are versioned; complete rows and generated tensors remain in
`data/runs/caption-ablation-*-evaluation/`.

| Validation measure | Full captions | Visible captions |
| --- | ---: | ---: |
| Successful color edits | 0.78% | 3.91% |
| Successful shape edits | 0% | 0% |
| Color edit preserves judged shape | 95.31% | 89.06% |
| Shape edit preserves judged color | 92.19% | 95.31% |
| Original color accuracy | 4.69% | 6.25% |
| Original shape accuracy | 16.41% | 16.41% |
| Seed-change pixel RMSE | 0.1970 | 0.1622 |
| Parameters | 413,827 | 413,827 |

The color-success gain is +3.125 percentage points, with paired interval
[+0.781, +6.250]; it is below the fixed five-point requirement. Preservation
of judged shape drops by 6.25 points, interval [−10.938, −1.563]. Original
shape accuracy is unchanged, but its difference interval is too wide to
establish the required non-regression margin. Pixel sensitivity improves
without sufficient semantic control. Therefore the default captions and demo
checkpoint are unchanged; this candidate is not scaled to a full training run.

The local vocabulary used in both arms has exactly the same 135 tokens and
ordering as a refit on all current train captions. Its stored maximum length is
82, versus 79 required by those captions; three extra positional embeddings
account for the 192-parameter difference from the older demo checkpoint.
Both experiment arms use exactly the same 82-position representation.
An inspection of 13 real training examples covered all 11 skin colors and
cases without glasses or hair; the contact sheet and selected metadata are
under `data/runs/caption-label-audit/`. This inspection does not validate every
approximate English label in the dataset.

## Next isolated intervention: pooled text in residual blocks

`time_conditioning_ablation.py` keeps full captions and the same 3,000-update
protocol. It pools the already-computed valid text features and adds a single
64-to-128 linear projection to the existing residual time vector. Cross-attention
at 8×8 remains. The extension has 8,192 weights, an increase below 2%, and no
extra Transformer or attention layer. The projection starts at zero: control
and candidate initially make exactly identical predictions. Tests verify this,
nonzero gradients for the projection, and padding invariance after learning.

This tests a cheaper route to multiple residual blocks before adding a second
spatial cross-attention. It is isolated in the experiment module; the production
U-Net is unchanged. The shared checkpoint config records the baseline components;
`experiment.json` records the additional route and its source hash. These
experimental weights must be loaded through the matching experiment module.

Use the same semantic and non-regression criteria as the caption experiment,
with a predeclared parameter ceiling of 1.02 times control. Parameter increases
inside the ceiling still require a semantic gain; the ceiling is not evidence
of improvement. No speed improvement is claimed from overlapping CPU runs.

```sh
.venv/bin/python -m experiments.time_conditioning_ablation train \
  --conditional --images 128 --validation-images 128 --batch-size 16 \
  --steps 3000 --device cpu --threads 4 --eval-every 1000 \
  --checkpoint-every 1000 --log-every 250 --samples 4 \
  --output data/runs/time-conditioning-ablation

.venv/bin/python -m experiments.time_conditioning_ablation evaluate \
  --checkpoint data/runs/time-conditioning-ablation/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --split validation --ordinary 16 --seeds 0 1 2 3 4 5 6 7 \
  --output data/runs/time-conditioning-ablation-evaluation

.venv/bin/python -m experiments.compare_ablation \
  data/runs/caption-ablation-full-evaluation/metrics.json \
  data/runs/time-conditioning-ablation-evaluation/metrics.json \
  --parameter-budget 1.02 --output data/runs/time-conditioning-comparison.json
```

## Pooled-text result

The added projection did not pass. The [comparison](results/time-conditioning-comparison.json)
and [run summary](results/time-conditioning.json) record the negative result.
Color-edit success is 0% versus 0.78% in control; shape-edit success remains 0%.
All 128 original prompt/seed outputs receive shape class 4 from the judge.
Original color accuracy falls to 3.13% and shape accuracy to 12.50%. Increased
preservation here comes with no successful edits and therefore has no value as
evidence of control. The extra 8,192 weights are not added to the production model.

## Next isolated intervention: velocity objective

`velocity_ablation.py` retains the original U-Net, full captions, schedule,
initialization and 3,000-update budget. It changes only the diffusion target:

```
v = sqrt(alpha_bar) * noise - sqrt(1 - alpha_bar) * clean
predicted_noise = sqrt(alpha_bar) * predicted_v + sqrt(1 - alpha_bar) * noisy
```

This parameterization is discussed in
[Salimans and Ho, section 4 and appendix D](https://arxiv.org/html/2202.00512v2).
Unweighted velocity MSE corresponds to `(SNR + 1)` weighting of clean-image
reconstruction error, whereas noise MSE corresponds to SNR weighting. At low
SNR the latter approaches zero. The experiment tests whether retaining the
reconstruction signal in this regime improves conditional learning under this
small budget; the previous failures do not prove that the noise objective is
the cause. No distillation, teacher or pretrained model is used.

The target adds no parameters and no extra denoiser calls. Prediction is
converted back to noise before the existing ancestral reverse loop. Tests
check exact velocity targets, reconstruction at the first and last timestep,
finite gradients and an oracle reconstruction through the complete sampler.
`training_metrics.validation_loss` continues to measure converted noise MSE;
its initial value differs analytically from the noise-prediction baseline and
must not be used to claim an image-quality gain. Training velocity loss is also
not numerically comparable to baseline training noise loss.

As with the pooled-text pilot, the extension is recorded in `experiment.json`
and its source hash, outside the shared baseline checkpoint config. Velocity
checkpoints **must** be sampled through the velocity experiment module: the
same-shaped denoiser weights represent a different target. They are not demo
replacements. The parameter ceiling returns to 1.0; all semantic, diversity and
non-regression criteria remain unchanged.

```sh
.venv/bin/python -m experiments.velocity_ablation train \
  --conditional --images 128 --validation-images 128 --batch-size 16 \
  --steps 3000 --device cpu --threads 4 --eval-every 1000 \
  --checkpoint-every 1000 --log-every 250 --samples 4 \
  --output data/runs/velocity-ablation

.venv/bin/python -m experiments.velocity_ablation evaluate \
  --checkpoint data/runs/velocity-ablation/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --split validation --ordinary 16 --seeds 0 1 2 3 4 5 6 7 \
  --output data/runs/velocity-ablation-evaluation

.venv/bin/python -m experiments.compare_ablation \
  data/runs/caption-ablation-full-evaluation/metrics.json \
  data/runs/velocity-ablation-evaluation/metrics.json \
  --output data/runs/velocity-comparison.json
```

## Velocity result and decision

The [velocity comparison](results/velocity-comparison.json) and
[run summary](results/velocity.json) preserve the third negative promotion result.
All four training arms used 3,000 updates; each evaluated 16 validation prompts
and eight fixed seeds (384 unique generations). Test and OOD remain unused for
model selection.

| Validation measure | Noise control | Velocity |
| --- | ---: | ---: |
| Successful color edits | 0.78% | 13.28% |
| Successful shape edits | 0% | 5.47% |
| Original color accuracy | 4.69% | 18.75% |
| Original shape accuracy | 16.41% | 14.84% |
| Color edit preserves judged shape | 95.31% | 59.38% |
| Shape edit preserves judged color | 92.19% | 83.59% |
| Seed-change pixel RMSE | 0.1970 | 0.0696 |
| Parameters | 413,827 | 413,827 |

The original-color accuracy gain is +14.06 points, paired interval
[+3.91, +28.13]. Successful color edits improve by +12.5 points, but their
prompt-level interval [0, +28.13] includes zero: pooling seeds as independent
observations would overstate the evidence. Preservation of judged shape drops
35.94 points, interval [−49.22, −23.44]. The candidate fails the frozen
non-regression and diversity criteria. The difference in original shape
accuracy also does not establish the required non-regression margin.

Reduced within-prompt pixel variation does not by itself prove collapse:
conditioning can legitimately reduce unconstrained variation, especially with
complete captions. The 80% diversity threshold is a conservative pilot rule,
not a calibrated perceptual measure. Even if that threshold were reconsidered
in a future protocol, the present candidate still fails the semantic confidence
and preservation checks. The judge's domain shift on generated images remains
a limitation; these numbers are not a substitute for a human shape review.

Decision: retain the existing demo and production architecture. Caption
simplification, the extra projection and the velocity objective are not
promoted, and the planned full-split/64×64 scaling is stopped at the pilot gate.
The velocity objective is the most promising follow-up because it increased
color accuracy with no model-size increase, but the conditioning problem is
not solved. A future run should first distinguish true attribute entanglement
from judge errors and confirm the color effect across more prompts/training
seeds; image-quality/KID and final test/OOD evaluation remain pending.
No claim of improved image quality or reliable prompt control is made for
any of these pilots.

The evaluator hash in these results identifies the code used for measurement.
A later presentation-only fix labels contact-sheet headers with the actual
requested seeds rather than hardcoded 0/1; all measured runs used seeds 0–7,
so their displayed headers were already correct and metrics are unaffected.

## Shared attention at two resolutions

`shared_attention_ablation.py` adds one application of the existing attention
to the 16×16 encoder features and their decoder skip connection, retaining its
8×8 application. Both feature maps have the same channel width, so the query
normalization and all attention weights are shared. There are no extra weights
or configuration options: 413,827 parameters, identical initial state to the
noise control. This isolates spatial access to text without widening the model
or combining the rejected velocity/projection/caption interventions.

The fixed protocol and all original acceptance criteria above apply unchanged:
128 train images, 128 validation images for noise MSE, 3,000 updates, batch 16,
seed 42, full captions, noise objective, linear schedule, 16 validation prompts
and generation seeds 0–7. A second application costs compute despite adding no
parameters. Record sampling time and training time; do not infer a speed ratio
from runs overlapping on CPU. Tests check identical initialization, gradients
through both resolutions and padding isolation.

The control checkpoint is reused and re-evaluated with the current evaluator
hash after the contact-sheet header fix. The regenerated vocabulary still has
the same 135 tokens in the same order and a maximum of 82. The worst supported
combination is now computed from all 18 longest labels, rather than the longest
observed training record. No training run or test/OOD selection is changed.

```sh
.venv/bin/python -m experiments.shared_attention_ablation train \
  --conditional --images 128 --validation-images 128 --batch-size 16 \
  --steps 3000 --device cpu --threads 4 --eval-every 1000 \
  --checkpoint-every 1000 --log-every 250 --samples 4 \
  --output data/runs/shared-attention-ablation

.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/caption-ablation-full/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --split validation --ordinary 16 --seeds 0 1 2 3 4 5 6 7 \
  --output data/runs/shared-attention-control-evaluation

.venv/bin/python -m experiments.shared_attention_ablation evaluate \
  --checkpoint data/runs/shared-attention-ablation/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --split validation --ordinary 16 --seeds 0 1 2 3 4 5 6 7 \
  --output data/runs/shared-attention-ablation-evaluation

.venv/bin/python -m experiments.compare_ablation \
  data/runs/shared-attention-control-evaluation/metrics.json \
  data/runs/shared-attention-ablation-evaluation/metrics.json \
  --output data/runs/shared-attention-comparison.json
```

These checkpoints require the experiment loader: baseline state-dict shapes
alone cannot identify whether attention was applied once or twice. No change
to the demo is authorized by the experiment merely running successfully.

### Shared-attention result

The [shared-attention summary](results/shared-attention.json),
[re-evaluated control](results/shared-attention-control.json) and
[paired comparison](results/shared-attention-comparison.json) record another
failed pilot. Successful color edits increased from 0.78% to 4.69%, a gain of
3.91 points with interval [0, 9.38], below the fixed five-point requirement.
Original color accuracy was 6.25% versus 4.69%; shape accuracy was 14.84%
versus 16.41%. Shape edits preserved judged color in 86.72% versus 92.19%,
and seed-change RMSE fell to 0.1359 versus 0.1970. Non-regression and diversity
criteria also failed. Noise MSE was 0.023589 versus 0.023968. Attention reuse
is not promoted and does not establish an image-quality improvement.

An exploratory matched/shuffled-caption diagnostic on 128 validation images
also found stronger text dependence at intermediate timesteps. At timestep 25,
noise MSE changed from 0.023510 to 0.025755 for shared attention, versus
0.023728 to 0.023750 for control. Both used fixed batches of 16, a cyclic
one-row caption shift inside each batch, and noise seed 10042 reset per
timestep. This diagnostic motivates further investigation; it does not replace
semantic evaluation. Its local results are under
`data/runs/shared-attention-text-signal-{control,candidate}.json`.

## Next isolated intervention: training duration

Before adding conditioning mechanisms, continue the **original noise control**
from 3,000 to 8,000 updates on the same 128 training images. The four-pair check
needed 8,000 updates to reconstruct its targets reliably; short-budget failures
do not rule out undertraining on the larger pilot. This experiment changes
only update count. It does not use shared attention or any other rejected
extension and adds no parameters, inference calls or dependencies.

The comparison deliberately allows a larger training budget, records the cost,
and requires all other protocol fields to match. The same color-improvement,
non-regression, diversity and parameter criteria apply unchanged. Evaluate only
the final 8,000-step checkpoint on the frozen 16 validation prompts and eight
seeds. Keep test/OOD untouched. A pass still requires full-split and quality
evaluation. A longer run alone is not evidence of improved images.

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --images 128 --validation-images 128 --batch-size 16 \
  --steps 8000 --device cpu --threads 4 --eval-every 1000 \
  --checkpoint-every 1000 --log-every 250 --samples 4 \
  --resume data/runs/caption-ablation-full/checkpoint.pt \
  --output data/runs/training-duration-ablation

.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/training-duration-ablation/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --split validation --ordinary 16 --seeds 0 1 2 3 4 5 6 7 \
  --output data/runs/training-duration-ablation-evaluation

.venv/bin/python -m experiments.compare_ablation \
  data/runs/shared-attention-control-evaluation/metrics.json \
  data/runs/training-duration-ablation-evaluation/metrics.json \
  --training-duration --output data/runs/training-duration-comparison.json
```

The `--training-duration` comparison requires strictly more updates and
examples with identical examples per update, model size, training configuration
hash, evaluator, judge, manifest, prompts and seeds. Standard architecture and
objective comparisons continue to reject unequal budgets. It changes none of
the semantic or non-regression thresholds.

The duration experiment also measures [validation KID](../docs/quality-evaluation.md)
on a separate fixed panel of 512 distinct validation prompts with one seed per
prompt. Inception-2048, RGB conversion, weight hash, 100 subsets of 128 and seed
42 are fixed before either quality score is inspected. The subset standard
deviation is not a confidence interval. KID and the contact sheets complement
the semantic gates; a small KID difference cannot rescue a failed conditioning
comparison. No claim of image-quality improvement is made from noise MSE alone.

### Duration result and saved candidate

The [8,000-step candidate](../checkpoints/conditional-pilot-128-32x32-step8000/README.md)
improves measured image quality and color conditioning without new layers or
weights relative to the matched 82-position control. It is saved separately;
it does not replace the demo or pass the complete promotion gate.

| Validation measure | 3,000 updates | 8,000 updates |
| --- | ---: | ---: |
| KID, 512 distinct prompts | 0.4534 | 0.0692 |
| KID subset standard deviation | 0.0144 | 0.0067 |
| Original color accuracy | 4.69% | 22.66% |
| Successful color edits | 0.78% | 12.50% |
| Original shape accuracy | 16.41% | 11.72% |
| Color edit preserves judged shape | 95.31% | 60.16% |
| Shape edit preserves judged color | 92.19% | 85.16% |
| Seed-change pixel RMSE | 0.1970 | 0.0773 |
| Parameters | 413,827 | 413,827 |

The successful-color-edit gain is +11.72 points, paired interval [+2.34, +24.22].
The primary semantic improvement criterion passes. Preservation, original
accuracy non-regression and diversity do not. Training MSE is not the basis of
the quality claim: [KID comparison](results/training-duration-quality-comparison.json)
gives a full-panel difference −0.3836, interval [−0.4006, −0.3690]. These intervals
capture prompt-panel sampling, not variability between training runs.

The [current demo quality score](results/current-demo-quality.json) is 0.1678
on the same 512 prompts. All those captions use at most 78 tokens, within its
historical limit of 79. The [candidate-versus-demo quality comparison](results/training-duration-vs-demo-quality-comparison.json)
has difference −0.0995, interval [−0.1095, −0.0904]. Because the demo uses the full
training split and a different budget, this establishes a panel-level quality
difference, not a controlled causal effect of training duration versus the demo.

Complete summaries: [duration run](results/training-duration.json),
[semantic comparison](results/training-duration-comparison.json),
[control quality](results/training-duration-control-quality.json),
[candidate quality](results/training-duration-candidate-quality.json).
Generated tensors and feature panels remain in the ignored run directories.
The saved candidate includes its model and full conditioning rows so it can be
inspected and re-evaluated. No test/OOD evaluation was performed for selection.

### Shape-judge audit and next priority

`audit_shape_probe.py` evaluates the frozen judge on all 969 real validation
images after global RGB gamma transforms. Gamma changes intensities while
preserving geometry and the black/white endpoints. With gamma 0.7/1.3, shape
predictions remain unchanged in only 75.54%/80.60% of cases, and shape accuracy
falls from 72.65% to 65.43%/65.33%. The [audit](results/shape-judge-photometric-audit.json)
records code, judge and manifest hashes. This exposes sensitivity to photometry;
it is not a calibrated correction for preservation scores on generated images.
The frozen gate is not retroactively relaxed or declared passed.

Before further architecture changes or scaling, validate a shape-specific
judge against photometric stress and blind geometry review. Then test partial
caption training as a separate intervention if independent attribute edits
still alter geometry. Full captions, extra attention and a longer run alone
have not established reliable control of individual attributes. Keep the
improved-quality checkpoint as a candidate, with these limits visible.

```sh
.venv/bin/python -m experiments.audit_shape_probe \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/shape-judge-photometric-audit.json
```

### Shape supervision and partial-caption protocols

`shape_probe_ablation.py` trains a matched pair of independent judges on the
7,757 real training images for ten epochs. Same initialization, batches,
optimizer and two forwards per update; the candidate alone applies a per-image
RGB gamma sampled uniformly in [0.6, 1.6] to the shape-supervision forward.
Color supervision always uses clean images. Checkpoints maximize the sum of
clean validation color and shape accuracy, without selecting on the stress audit.
On the 969 validation images, accept only if neither clean accuracy drops more
than one percentage point and, at both audit gammas 0.7 and 1.3, shape accuracy
improves at least three points and prediction preservation improves at least
five points. This audit cannot establish correctness on generated images;
blind geometry review remains necessary before replacing the frozen judge.

The next generator intervention, `partial_caption_ablation.py`, changes only
training text. Half of examples retain all 18 clauses; otherwise choose a count
uniformly from 1 to 17 and that many clauses uniformly without replacement,
preserving their original order. There are no empty or null captions. The
step-local RNG (seed + 100000 + completed updates) leaves model/noise RNGs alone
and reproduces captions after resume. Vocabulary, 82-token capacity, architecture,
optimizer, first 128 train/validation images, batch 16 and 8,000 updates match
the saved standard candidate. Compare against that candidate, whose training
used full captions throughout. The checkpoint forward and sampler stay standard.

Evaluate both arms with full captions and with captions specifying only face
color and shape, on the same 16 validation IDs and eight seeds. Apply the existing
paired semantic gates separately to both panels; other omitted attributes are
free, not correctness targets. Quality uses the frozen 512-prompt full-caption
KID panel. Accept a partial-caption candidate only if both semantic panels pass
and the paired upper 95% bound of the full-panel KID difference is at most 0.01.
No passing result automatically replaces the demo or proves full-split quality.
If the judge intervention fails its checks, retain the original frozen judge
for both generator arms and state its known photometric limitation.

```sh
.venv/bin/python -m experiments.shape_probe_ablation --output data/runs/shape-probe-control
.venv/bin/python -m experiments.shape_probe_ablation --augmented --output data/runs/shape-probe-gamma
.venv/bin/python -m experiments.partial_caption_ablation train partial \
  --conditional --images 128 --validation-images 128 --steps 8000 \
  --batch-size 16 --timesteps 100 --base-channels 32 --device cpu --seed 42 \
  --log-every 250 --checkpoint-every 1000 --eval-every 1000 --samples 4 \
  --output data/runs/partial-caption-8000
.venv/bin/python -m experiments.partial_caption_ablation evaluate face \
  --checkpoint data/runs/partial-caption-8000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --ordinary 16 --split validation --output data/runs/partial-caption-face
```

The [matched judge comparison](results/shape-probe-comparison.json) fails its
predeclared acceptance checks. Clean shape accuracy is 72.24% control / 72.14%
candidate, and color 98.45% / 99.07%. At gamma 0.7, shape preservation improves
78.53% → 84.73%, but shape accuracy drops 69.35% → 67.60%. At gamma 1.3,
preservation improves 80.80% → 92.57% and accuracy 62.85% → 73.37%.
Stability alone does not mean correctness. Keep the original frozen judge for
both generator arms; no judge is promoted and no blind review is claimed.
Matched checkpoints/history remain in `data/runs/shape-probe-{control,gamma}`.

### Partial-caption result: rejected

The 8,000-update partial-caption run finished on the same 128 training images,
128 validation images and 128,000 examples as the saved full-caption candidate.
The config, image lists, initialization seed, model size (413,827 parameters),
and evaluation prompts/seeds match. Standard checkpoint inference still supports
the actual 82-token longest structured prompt; a sampled output was finite.

| Validation metric | Full training, full prompt | Partial training, full prompt | Full training, short prompt | Partial training, short prompt |
| --- | ---: | ---: | ---: | ---: |
| Original color accuracy | 22.66% | 13.28% | 15.63% | 10.94% |
| Original shape accuracy | 11.72% | 12.50% | 17.19% | 13.28% |
| Successful color edit | 12.50% | 1.56% | 4.69% | 6.25% |
| Successful shape edit | 2.34% | 0.78% | 7.03% | 1.56% |
| Color edit preserves judged shape | 60.16% | 88.28% | 60.16% | 71.09% |
| Shape edit preserves judged color | 85.16% | 86.72% | 64.06% | 66.41% |
| Mean seed-change RMSE | 0.07726 | 0.10154 | 0.10411 | 0.11064 |

Each panel uses the same 16 validation IDs, eight seeds and 384 distinct
generations per arm. Paired whole-prompt bootstrap gives a full-prompt color-edit
success difference of −10.94 percentage points, 95% interval [−21.09, −2.34].
For short prompts the difference is +1.56 points, interval [−4.69, +7.81]; shape
edit success falls 5.47 points. Both panels fail the frozen semantic gate.
Color-edit pixel RMSE falls from 0.04446 to 0.01151 for full prompts, and from
0.10196 to 0.03187 for short prompts. Together with poor edit success, this
suggests weaker response to text; greater judged preservation alone is not a
successful intervention.

Noise validation MSE improves 0.018875 → 0.017903, but does not establish prompt
fidelity or image quality. KID was not run after the semantic rejection, and no
quality improvement is claimed. No test/OOD data was evaluated. No judge,
generator architecture, tokenizer or demo replacement is promoted. This is one
training seed on a small training subset, not proof that partial captions fail
under every training regime.

Results: [full-prompt comparison](results/partial-caption-full-comparison.json),
[short-prompt comparison](results/partial-caption-face-comparison.json),
[training](results/partial-caption-training.json),
[decision and provenance](results/partial-caption-decision.json).
Metric summaries include hashes and paths of complete per-prompt JSONs in
`data/runs/partial-caption-{control-face,candidate-full,candidate-face}`; the
checkpoint and resumable history remain in `data/runs/partial-caption-8000`.
The [fixed four-prompt sample comparison](results/partial-caption-samples.png)
uses identical full captions and seeds, selected before comparing results.

### Current demo selection

After these experiments, the user requested that the demo always use the best
evaluated model available. It now uses the saved full-caption 8,000-update
checkpoint for its better measured image quality (KID 0.0692 versus 0.1678 for
the historical demo). The failed semantic gates and rejected pilots above remain
unchanged; this demo choice does not establish reliable independent attribute
control. Future verified improvements must update the explicit demo checkpoint.

### CFG protocol

`cfg_ablation.py` isolates classifier-free guidance without new parameters or
layers. Train from scratch on the same first 128 sorted training images and
128 validation images as the current demo candidate: seed 42, batch 16,
8,000 updates, noise objective, full captions, 82 positions, 100 diffusion
steps and the unchanged optimizer. Independently replace each complete caption
with BOS/EOS with probability 0.1. Both tokens remain valid; all other positions
are padded. Null embeddings are learned through the existing text encoder.
The step-local RNG (seed + 200000 + completed updates) does not consume model
or noise RNG state, and resumes exactly. Validation MSE uses full captions.

Evaluate guidance strengths 1, 2 and 3 on the same fixed 16 validation prompts
and eight seeds, preserving the entire noise stream for every paired edit.
The reverse chain uses `eps_null + s * (eps_text - eps_null)` before clean-image
clipping. Scale 1 is bitwise the standard conditional sampler and needs one
denoiser call per step; scales 2/3 use two. Both encoded contexts are cached.
Training provenance and source hash are required to sample with guidance;
historical weights without null-text training are rejected.

Scale 2 is the primary predeclared CFG comparison against the current demo;
scale 1 isolates the training change and scale 3 checks sensitivity to strength.
Use the existing paired semantic gate (including non-regression and seed
diversity), then the fixed 512-prompt KID panel with paired upper 95% difference
bound at most 0.01. Intervals are pointwise. A promising diagnostic scale must
be confirmed on a second, disjoint validation prompt panel before being selected
instead of the primary scale. No test/OOD selection, postprocessing or judge
replacement is included. The original judge's photometric limitation remains.
Keep the existing demo unless a candidate improves the measured tradeoff.

```sh
.venv/bin/python -m experiments.cfg_ablation train \
  --conditional --images 128 --validation-images 128 --steps 8000 \
  --batch-size 16 --timesteps 100 --base-channels 32 --device cpu --seed 42 \
  --log-every 250 --checkpoint-every 1000 --eval-every 1000 --samples 4 \
  --output data/runs/cfg-8000
.venv/bin/python -m experiments.cfg_ablation evaluate 2 \
  --checkpoint data/runs/cfg-8000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --ordinary 16 --split validation --output data/runs/cfg-8000-scale2
.venv/bin/python -m experiments.cfg_ablation quality 2 \
  --checkpoint data/runs/cfg-8000/checkpoint.pt \
  --inception-weights data/cache/metrics/weights-inception-2015-12-05-6726825d.pth \
  --output data/runs/cfg-8000-scale2-quality
```

### CFG result: quality improvement, semantic rejection

The run finished at 8,000 updates / 128,000 examples with unchanged model size.
Full-caption validation noise MSE is 0.018475 versus 0.018875 for the control.
The exact null-caption count is 12,702 / 128,000. The final checkpoint produces
finite samples of the 82-token maximum at all three guidance strengths.

| Validation metric | Current demo | CFG 1 | CFG 2 (primary) | CFG 3 |
| --- | ---: | ---: | ---: | ---: |
| Original color accuracy | 22.66% | 16.41% | 28.91% | 32.03% |
| Original shape accuracy | 11.72% | 8.59% | 9.38% | 13.28% |
| Successful color edit | 12.50% | 4.69% | 7.81% | 9.38% |
| Successful shape edit | 2.34% | 0.78% | 1.56% | 4.69% |
| Color edit preserves judged shape | 60.16% | 76.56% | 58.59% | 57.81% |
| Shape edit preserves judged color | 85.16% | 81.25% | 76.56% | 68.75% |
| Mean seed-change RMSE | 0.07726 | 0.09160 | 0.08983 | 0.08940 |

Each arm uses the same 16 validation IDs, eight seeds, captions and edit targets,
with 384 distinct generations. All three semantic comparisons fail. Guidance 2
raises point color accuracy but its paired difference interval [−7.81, +20.31]
percentage points includes zero. Its color-edit success difference is −4.69
points, interval [−12.50, +2.34]; unedited color preservation falls 8.59 points,
interval [−16.41, −0.76]. Guidance 3 also decreases color-edit success and
unedited color preservation. The second disjoint panel was not used because
neither diagnostic scale passed the initial gate. No test/OOD data was evaluated.

The primary scale's 512-prompt quality evaluation improves raw subset KID mean
0.069217 → 0.062789 (subset standard deviations 0.006667 / 0.004985, not CIs).
The full-panel estimates are 0.068589 / 0.062833, paired difference −0.005756,
95% interval [−0.009900, −0.001481]. The quality gate passes, but the combined
acceptance fails because of weaker independent attribute editing. Guidance 1/3
KID was not measured. Sampling timings were collected with concurrent CPU jobs
and should not be interpreted as isolated speed comparisons; guidance 2/3 use
two denoiser calls per step, while scale 1 uses one.

The [saved CFG quality candidate](../checkpoints/conditional-cfg-pilot-128-32x32-step8000/README.md)
preserves the checkpoint, primary metrics and provenance. Keep the current demo
for its better verified tradeoff for attribute edits. A lower KID alone does not
override the agreed semantic acceptance criteria. This result concerns this
single-seed pilot and does not establish that CFG fails for other training regimes.
The original shape judge remains imperfect; no blind human review is claimed.

Results: [training](results/cfg-training.json), [frozen protocol](results/cfg-protocol.json),
[scale 1 comparison](results/cfg-scale1-comparison.json),
[scale 2 comparison](results/cfg-scale2-comparison.json),
[scale 3 comparison](results/cfg-scale3-comparison.json),
[quality comparison](results/cfg-scale2-quality-comparison.json),
[decision](results/cfg-decision.json).
The [fixed-prompt visual comparison](results/cfg-guidance-comparison.png) includes
all three strengths alongside the demo. Full unpromoted sample tensors and
quality features remain in the ignored run directories.

## Current training selection: 1,024 images

The next training dataset is the frozen
[1,024-image selection](results/stratified-1024-selection.json), requested by the
user. It includes all 512 images from the earlier selection and 512 additional
train images. The existing selector and seed 42 cover all 75 observed train
color/shape pairs with 13–14 images per pair. All values of the 18 attributes
are represented, including all 111 hairstyles; this does not imply balanced
joint coverage of all attributes.

```sh
.venv/bin/python -m experiments.stratified_selection --count 1024 --seed 42 \
  --output experiments/results/stratified-1024-selection.json
```

The output is frozen; regeneration requires a new path. Future training commands
must explicitly pass
`--training-selection experiments/results/stratified-1024-selection.json`.
Historical runs below keep their original selections and results.

The [verification](results/stratified-1024-verification.json) confirms train-only
unique IDs, inclusion of the previous selection, deterministic regeneration,
attribute coverage, dataset loading and captions without unknown tokens. The
longest selected caption uses 79 tokens within the unchanged 82-token capacity.
All five selection tests pass. Selection alone does not establish model
improvement; the completed training result follows below. Network, inference
prompt handling and demo checkpoint remain unchanged.

### 1,024-image training protocol

The [prospective protocol](results/stratified-1024-training-protocol.json) fixes
from-scratch canonical-caption training at 8,000 updates, batch 16, seed 42,
128,000 examples and 125 epochs. Architecture, vocabulary, optimizer and sampling
remain unchanged. Only final weights are evaluated. This isolates dataset
expansion at the historical 512-image pilot's update budget; caption-order
augmentation is a separate intervention and is not enabled in this run.

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional --conditional \
  --training-selection experiments/results/stratified-1024-selection.json \
  --validation-images 128 --steps 8000 --batch-size 16 --timesteps 100 \
  --base-channels 32 --learning-rate 0.0002 --seed 42 --device cpu --threads 4 \
  --log-every 500 --checkpoint-every 2000 --eval-every 2000 --samples 4 \
  --output data/runs/stratified-1024-8000
```

The existing paired semantic and quality evaluation panels and demo acceptance
criteria are frozen before training. A descriptive 512/8k comparison is also
reported. Assistant review covers every fixed seed0/1 edit case. No promotion
follows from training loss or image quality alone; all existing demo gates must
pass.

### 1,024-image result: training completed, promotion rejected

The final checkpoint completes 8,000 updates, 128,000 examples and 125 epochs.
Fixed validation noise MSE is 0.01678684. Complete configuration matches 512/8k
except selected train count/fingerprint; initial validation MSE and all final
training RNG states match exactly. All 112 tests pass, the full 82-token standard
sample is finite, and cached evaluation sampling/predictions reproduce exactly.

Color-edit success is 29.69%, equal to 512/8k and above the demo's 12.50%, but the
demo paired gain interval [−5.47,+39.08] points fails improvement confidence.
Shape-edit success is 0.78%; its non-regression lower bound −5.47 points fails
the −5-point margin. Original-color accuracy non-regression also fails. Both
unedited-attribute preservation gates, diversity and parameter count pass.

Validation KID subset mean is 0.10665 versus 0.06922 for the demo and 0.10465 for
512/8k. Full-panel demo difference +0.037446 [+0.030202,+0.045680] fails quality
non-regression. Against 512/8k the descriptive difference +0.001350
[−0.004083,+0.007088] establishes no quality improvement or worsening; color
preservation during shape edits improves 81.25%→95.31%. All 32 fixed visual
cases were reviewed: some color edits work, but many shape edits remain nearly
unchanged. Review remains exploratory and does not replace the frozen decision.

The [complete bundle](../checkpoints/conditional-stratified-1024-32x32-step8000/README.md)
preserves weights, source protocol, candidate/control tensors/features, audits
and review. The [decision](results/stratified-1024-decision.json) rejects promotion;
the explicit demo remains unchanged. This tests increased variety at fixed
updates, with half the exposures per image; it does not settle whether a longer
training budget or a separate caption-order experiment would help.

## 512-image stratified selection

The frozen [selection](results/stratified-512-selection.json) covers all 75 face
color/shape pairs observed in the 7,757-image train split, with 6–7 distinct images
per pair. Remaining allocation minimizes squared color and shape marginal counts;
seed 42 fixes ties and within-pair image selection. Only train CSVs inform this
selection. This changes sample count and stratification together, so it does not
isolate their separate effects.

Train the unchanged full-caption DDPM from scratch for 8,000 updates, batch 16
(128,000 examples; 250 epochs). The 128-image control uses the same update budget,
initial weights, optimizer, validation subset, noise schedule, and 82-token
vocabulary. The model has 413,827 parameters. No CFG or caption augmentation is
used. The [protocol](results/stratified-512-protocol.json) freezes acceptance before
training results are available.

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional --conditional \
  --training-selection experiments/results/stratified-512-selection.json \
  --validation-images 128 --steps 8000 --batch-size 16 --timesteps 100 \
  --base-channels 32 --seed 42 --device cpu --threads 4 --log-every 250 \
  --checkpoint-every 1000 --eval-every 1000 --samples 4 \
  --output data/runs/stratified-512-8000
```

`experiments.compare_selection evaluate` fixes attribute edit targets to the
control's observed train pairs, all covered by the candidate. The standard
conditioning evaluator, probe, 16 validation IDs and seeds 0–7 remain unchanged.
The wrapper records its source hash and reference checkpoint hash. Its `compare`
command verifies both original training config hashes, permits only train count
and source fingerprint to change, checks identical actual captions, then applies
the existing semantic, preservation and diversity gates. Quality uses the same
512-prompt panel and paired KID comparison as previous pilots. The current demo
stays selected unless the combined semantic and quality gates pass.

The completed [512-image candidate](../checkpoints/conditional-stratified-512-32x32-step8000/README.md)
passes the primary color-edit gate: 12.50% → 29.69%, paired gain +17.19 points,
95% interval [+3.11, +32.05]. Seed diversity increases without new parameters.
The complete semantic gate fails its non-inferiority checks, and validation KID
worsens from 0.06922 to 0.10465 (full-panel delta +0.03610, paired 95% interval
[+0.02957, +0.04350]). The lower noise MSE, 0.01769 versus 0.01887, does not
establish improved image quality. The demo retains the 128-image checkpoint.
All metrics, paired comparisons and the decision are saved under
`experiments/results/stratified-512-*`; the model bundle preserves weights,
training state, selection, source audit, prompts and examples.

## Model logic audit

The [logic audit](../docs/model-logic-audit.md) checks the DDPM equations and full
reverse chain, real-checkpoint text gradients, train/inference agreement,
source fingerprints and processed-image split boundaries. No blocking training
error was found in those checks. Its reproducible
[real-checkpoint results](results/model-logic-audit.json) cover the current demo
and the stratified 512-image candidate without updating weights.

The generic ablation comparator now requires identical actual captions unless
`--caption-intervention` is explicit, and verifies every declared seed occurs
exactly once for every prompt. Missing pairs or different requests can no longer
pass as a matched model comparison. Rechecking the saved stratified and CFG
comparisons leaves their numerical results and acceptance decisions unchanged.

## Stratified 512-image continuation: 8k to 16k

The [prospective protocol](results/stratified-512-duration-protocol.json) fixes a
continuation of the same 512-image checkpoint to 16,000 total updates (256,000
examples; 500 epochs). Optimizer, sampler and RNG state resume exactly; model,
training IDs, full captions, schedule, learning rate and validation stay fixed.
The final checkpoint is evaluated, without choosing an intermediate loss minimum.

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional --conditional \
  --training-selection experiments/results/stratified-512-selection.json \
  --validation-images 128 --steps 16000 --batch-size 16 --timesteps 100 \
  --base-channels 32 --seed 42 --device cpu --threads 4 --log-every 250 \
  --checkpoint-every 1000 --eval-every 1000 --samples 4 \
  --resume checkpoints/conditional-stratified-512-32x32-step8000/checkpoint.pt \
  --output data/runs/stratified-512-16000
```

`experiments.compare_training_quality` applies two separate decisions. The
`duration` decision requires a negative upper paired 95% KID-difference bound
against 512/8k, and semantic/edit/preservation/original-accuracy lower bounds of
at least −5 percentage points, retained seed diversity and identical size.
It does not require another five-point color gain. The `demo` decision additionally
requires a five-point color-edit gain with a positive lower bound against the
demo, and a KID-difference upper bound at most +0.01, under the same non-regression
margins. Both decisions must pass before promotion.

The same conditioning IDs, eight seeds and control edit targets are retained;
quality uses the same 512-prompt panel. The 512/8k comparison isolates duration;
the demo comparison also changes training data and cannot attribute differences
to duration alone. No test/OOD data inform either decision.

### Completed continuation and acceptance

The [saved final checkpoint](../checkpoints/conditional-stratified-512-32x32-step16000/README.md)
reaches 16,000 updates, 256,000 examples and 500 epochs. Resume history and training
IDs match the source exactly; the maximum 82-token prompt generates finite output.
No model layers or parameters change. Additional CPU training takes 1,556 seconds.

KID subset mean improves from 0.10465 to 0.03294, below the demo's 0.06922.
Full-panel paired differences are −0.072379 [−0.079324, −0.066364] against 512/8k
and −0.036283 [−0.042154, −0.030904] against the demo. Original color/shape accuracy
rises to 42.19%/22.66%; color/shape edit success reaches 35.16%/5.47%.

The [duration decision](results/stratified-512-duration-decision.json) fails
semantic-edit non-inferiority, unedited-attribute preservation and diversity
retention. Shape preservation during color edits falls from 69.53% to 53.13%,
paired difference −16.41 points [−24.22, −7.81]. Seed RMSE retains 79.0% of its
8k value against the frozen 80% requirement. The [demo decision](results/stratified-512-duration-demo-decision.json)
fails only unedited-attribute preservation: its shape-preservation difference
is −7.03 points [−21.09, +5.47], which does not establish non-inferiority within
five points or prove degradation. The shape probe is photometrically sensitive;
these scores do not substitute for a blind geometry assessment.

Both decisions must pass. The [final decision](results/stratified-512-duration-final-decision.json)
therefore retains the demo despite the quality gain. No test/OOD evaluation or
post-hoc threshold change is used. Full-panel uncertainty covers prompts, not
independent training runs. See [duration KID](results/stratified-512-duration-quality-comparison.json)
and [demo KID](results/stratified-512-duration-demo-quality-comparison.json).

Recompute the duration decision from preserved reports:

```sh
.venv/bin/python -m experiments.compare_training_quality \
  --control checkpoints/conditional-stratified-512-32x32-step8000/conditioning-metrics.json \
  --candidate checkpoints/conditional-stratified-512-32x32-step16000/conditioning-metrics.json \
  --control-config checkpoints/conditional-stratified-512-32x32-step8000/config.json \
  --candidate-config checkpoints/conditional-stratified-512-32x32-step16000/config.json \
  --quality-comparison experiments/results/stratified-512-duration-quality-comparison.json \
  --mode duration --output data/runs/stratified-512-duration-rechecked.json
```

## Label-hidden shape-edit review

The [exploratory review](results/shape-edit-review/README.md) compares 512/8k and
512/16k on all 16 fixed validation prompts and seeds 0/1, with shuffled model
labels and pair order. Ratings were recorded before opening the key. On 32
color-edit pairs per model, assistant review finds 26/21 with no clear outline
change, 0/2 visibly different and 6/9 uncertain. This is not human validation or
evidence of non-inferiority. Sixteen identity and sixteen gamma controls produce
no false visible-change judgments, with one uncertain case in each group.

Global gamma changes the frozen probe's shape prediction on 28–40% of 16k
original generations and 34–45% of 8k originals without moving pixels. All 1,024
saved shape predictions reproduce exactly, excluding a row/image alignment
mistake. Photometric sensitivity cannot quantify probe error on actual edits or
excuse generator regressions. The frozen gates and demo remain unchanged. Human
ratings on the saved sheets are the next useful check before another generator
intervention; the rejected gamma-augmented probe is not promoted or repeated.

## Complete-caption order experiment

The [prospective diagnostic](results/caption-order-protocol.json) changes only
clause order at inference for the stratified 512/16k checkpoint. On the fixed 16
validation prompts and eight seeds, mean order-only RMSE is 0.13143 versus
seed-change RMSE 0.09765. The paired 95% interval for order minus half seed RMSE
is [0.06580, 0.10049]. Reversal/shuffling changes probe color predictions on
77.34%/72.66% of originals. These are prediction changes, not measured accuracy.
Assistant review finds clear content changes in all 32 prespecified seed-0/1
cases. See [saved evidence](results/caption-order-diagnostic/decision.json) and
sheets. Both predeclared screening gates pass. This does not establish the cause
of independent-edit failures or an architecture bug.

The [training protocol](results/caption-order-training-protocol.json) freezes two
matched 2,000-update continuations from the same 16k checkpoint. The control
retains canonical order. The candidate keeps canonical captions half the time
and otherwise shuffles all 18 intact clauses, without dropping values. The local
step-based augmentation RNG leaves training/noise streams unchanged. Architecture,
optimizer, vocabulary, image selection and validation stay fixed. The experiment
wrapper changes training batch preparation only; validation and standard
checkpoint loading remain unchanged.

```sh
.venv/bin/python -m experiments.caption_order_training train mixed \
  --conditional --training-selection experiments/results/stratified-512-selection.json \
  --validation-images 128 --steps 18000 --batch-size 16 --timesteps 100 \
  --base-channels 32 --seed 42 --device cpu --threads 4 --log-every 250 \
  --checkpoint-every 1000 --eval-every 1000 --samples 4 \
  --resume checkpoints/conditional-stratified-512-32x32-step16000/checkpoint.pt \
  --output data/runs/caption-order-mixed-18000
```

Use `canonical` and a separate output for the control. Evaluate both final
checkpoints with `experiments.compare_selection evaluate`, using the original
128/8k demo as `--control`; this freezes actual edit targets. Evaluate order-only
robustness with `experiments.caption_order_training robustness --checkpoint ...
--evaluation ... --output ...`. The candidate must reduce order RMSE by at least
25% with paired upper bound below zero and both permutations improving, while
passing semantic, preservation, original-accuracy, diversity, size and KID
non-regression gates. A passing pilot also needs the existing demo comparison
before replacement. Full details are frozen in the protocol, before training.

### Complete-caption order result: rejected

Both matched runs finish at 18k updates, 288,000 examples and 562.5 epochs. They
preserve the exact 16k history prefix and share final training RNG/sampler
cursors. Both standard checkpoint loaders generate finite output for the full
82-token prompt. All 98 tests pass.

Mixed-order training reduces order RMSE 0.12154 → 0.07394 (39.16%), paired delta
interval [−0.06326, −0.03137], passing the primary robustness gate. But canonical
color-edit success falls 35.16% → 18.75%, and original color accuracy 42.19% →
21.88%; paired differences have intervals [−32.81, −0.78] and [−35.16, −6.23]
percentage points. The semantic-edit, preservation and original-accuracy gates
fail. KID subset mean worsens 0.02446 → 0.03510; full-panel paired difference
+0.010248 [0.007810, 0.013033] fails the +0.01 upper-bound margin. Diversity and
parameter-count gates pass. See the [final decision](results/caption-order-decision.json).

Assistant review of all 32 fixed seed-0/1 cases confirms less severe order
sensitivity but uneven responses to requested color edits. This is not blind
human validation and does not override the frozen gates. The [bundle](../checkpoints/caption-order-512-32x32-step18000/README.md)
preserves both checkpoints, complete reports, sample sheets, review and source
hashes. This pilot does not establish that order augmentation always fails;
only this continuation and budget were tested. No production change is adopted.

The canonical 18k control improves KID versus 16k (0.02446 versus 0.03294). A
separate [existing-criteria demo check](results/caption-order-control-demo-decision.json)
still fails color-gain confidence, preservation and original-accuracy margins.
This is an additional comparison of the control, not a redefinition of the
mixed-order pilot. The demo remains on the explicit 128/8k checkpoint.

## Tiny-set acquisition of attributes across prompt orders

The user rejected inference-time prompt canonicalization. This diagnostic keeps
actual inference text intact. The [prospective protocol](results/attribute-learning-protocol.json)
compares two from-scratch networks with the current architecture, same seed,
optimizer, vocabulary and eight training targets. The [selection](results/attribute-learning-selection.json)
is crossed and balanced: four colors (0,3,7,10), two shapes (0,5), one image per
cell, no glasses or facial hair. Selection is seeded metadata-only; no pixel or
outcome selection is used. Other attributes differ and are not balanced.

Both arms receive 8,000 updates, batch eight, 64,000 examples. Canonical training
uses fixed clause order; mixed training retains canonical order half the time
and otherwise permutes all 18 complete clauses. The first model and batch hashes
are recorded to verify identical initialization and inputs. Final RNG and sampler
cursors are checked. Neither network resumes previously trained weights.

```sh
.venv/bin/python -m experiments.attribute_learning train mixed \
  --conditional --training-selection experiments/results/attribute-learning-selection.json \
  --validation-images 8 --steps 8000 --batch-size 8 --timesteps 100 \
  --base-channels 32 --seed 42 --device cpu --threads 4 --log-every 500 \
  --checkpoint-every 2000 --eval-every 2000 --samples 4 \
  --output data/runs/attribute-learning-mixed
```

Repeat with `canonical` and a new output. Evaluate with `experiments.attribute_learning
evaluate --checkpoint ... --data-root data/raw/cartoonset10k --probe
checkpoints/conditional-full-32x32-step5000/attribute-probe.pt --output ...`.
Sampling passes the exact canonical, reverse and fixed-shuffle prompts directly
into the standard model. For each order, target acquisition requires >=95%
nearest-target accuracy, >=90% matches inside the existing foreground radius,
and >=6/8 accepted seeds per target. Independent color-only/shape-only caption
contradictions must increase fixed-corruption noise MSE by >=25% overall and
increase it on >=6/8 targets. All thresholds are frozen before training.

This separates complete-caption memorization from evidence that the network uses
the named color/shape fields. Contradiction MSE is not a semantic edit metric.
Paired single-attribute generations are also saved and reviewed for all eight
targets and seeds0/1. The frozen probe is calibrated on the eight real targets
and remains secondary, with its known shape limitation. No tiny-set KID or
diversity-quality improvement is claimed. Success does not demonstrate general
prompt composition; failure at a finite budget does not prove an architectural
limit. No inference canonicalizer, production change or demo promotion is made.

### Tiny-set result: acquisition not demonstrated

Both from-scratch runs finish at 8k updates with identical initial weights,
canonical first batch, complete configuration and final RNG/sampler states.
Canonical training reconstructs all 64 original-order requests inside the
target match radius, but only 2/64 reverse and 1/64 shuffled requests. Its
color contradiction ratio is 1.113, below 1.25; its shape ratio is 2.520.
The latter is dependence, not proof of correct independent editing.

Mixed-order training accepts 55/64 canonical, 50/64 reverse and 45/64 shuffled
requests, improving reordered reconstruction. It still fails the declared
reconstruction gates. All color/shape contradiction checks fail: ratios are
1.001–1.025. Neither arm passes the prospective acquisition decision.

The classifier recognizes all eight real colors/shapes correctly. Canonical-order
color edits score 0/16 for both arms; shape edits score 2/16 and 0/16 respectively.
Assistant review of all 96 fixed target/seed/order/arm triplets confirms mostly
unchanged colors and some changes to hairstyle/identity during canonical shape
edits. Review is exploratory; edited captions have no exact ground-truth targets.

The [complete bundle](../checkpoints/attribute-learning-8-32x32-step8000/README.md)
preserves both final checkpoints, all evaluation tensors, reports and sheets.
[Decision](results/attribute-learning-decision.json) and
[runtime audit](results/attribute-learning-runtime.json) preserve the frozen
criteria and actual configuration checks. All 102 tests pass. No architecture,
inference prompt processing or demo choice is changed. These results support
testing paired image examples that isolate one attribute; they do not justify
claiming that more updates or a larger network will solve the conditioning issue.

## Availability of single-attribute training pairs

The [training-only audit](results/attribute-pair-availability.json) finds zero
image pairs with equal other 17 attributes for either face color or face shape
among all 7,757 training images. Ignoring glasses color only when glasses are
absent also yields zero pairs. This exception is an audit of availability, not
a change to captions or model inputs. The auditor binds its result to the full
training metadata and manifest hashes and never reads validation/test/OOD CSVs.

```sh
.venv/bin/python -m experiments.attribute_pairs \
  --output data/runs/attribute-pair-availability.json
```

The [nearest-match diagnostic](results/attribute-pair-nearest-diagnostic.json)
checks the previous eight targets against the training set. Changing face color
requires at least 5–6 additional attribute differences in the closest available
images; changing face shape requires at least five. These are confounded examples,
not exact counterfactual targets. No pair-based training is started from them.

The [official dataset page](https://google.github.io/cartoonset/download.html)
describes layered artwork and distributes raster images with attributes. The
[official repository](https://github.com/google/cartoonset) contains the website
code, not a renderer. No original rendering assets were found in these sources
or in the local project. Preparing exact synthetic pairs would require a separate,
explicitly validated data-generation method. Exact pairs would aid diagnosis;
their absence does not prevent learning from a more varied unpaired dataset or
testing the approved decoder cross-attention intervention. All 107 tests pass.

## Independent decoder attention: prospective pilot

The user excluded AdaGN and approved one dedicated cross-attention block after
`up16`, before the final upsampling to 32×32. Its 32-wide queries read the existing
64-wide text tokens, with weights independent of the 8×8 bottleneck attention.
The [frozen protocol](results/decoder-attention-protocol.json) adds 6,336 parameters
(413,827 → 420,163, +1.53%). It changes no prompt, caption, dataset, resolution,
base width, convolutional depth, objective or learning rate.

This is a matched continuation from the 512-image 16k checkpoint to 18k. The
canonical 18k control from the previous experiment is reused with full provenance
and identical configuration. All existing weights, AdamW moments, history,
sampler and RNG states transfer unchanged. Only the new attention parameters
start fresh; the output projection is zero so initial predictions are identical.
The experiment preserves original optimizer parameter ordering and appends the
new parameters. The shared checkpoint config describes the unchanged training
setup; `experiment.json` explicitly identifies the additional architecture.
Experimental weights require this module's loader patch and cannot silently load
as a baseline model.

```sh
.venv/bin/python -m experiments.decoder_attention train \
  --conditional --resume checkpoints/conditional-stratified-512-32x32-step16000/checkpoint.pt \
  --training-selection experiments/results/stratified-512-selection.json \
  --validation-images 128 --steps 18000 --batch-size 16 --timesteps 100 \
  --base-channels 32 --seed 42 --device cpu --threads 4 --log-every 500 \
  --checkpoint-every 1000 --eval-every 1000 --samples 4 \
  --output data/runs/decoder-attention-18000
```

The existing semantic gate requires >=5-point color-edit gain with positive
paired lower bound, non-regression for both edits, preservation and original
accuracy, >=80% seed diversity and <=2% parameter growth. In addition, full-panel
KID delta upper bound must be <=0.01; order RMSE must be <=1.10 control with
paired delta upper bound <=0.01. All gates must pass before a separate existing
demo comparison. Final weights alone are selected; all fixed examples are
reviewed by the assistant. No success is claimed from lower noise loss alone.

### Dedicated decoder-attention result: rejected

The continuation completes with all 112 tests passing and exact matching of
training configuration, first continuation loss, source history prefix, IDs,
final RNG and sampler state. New parameters receive 2,000 AdamW updates; existing
parameters retain their state and reach 18k. Sampling works with the full
82-token prompt. No AdaGN, caption augmentation or inference rewrite is used.

Color-edit success changes 35.16% → 36.72%, paired gain interval [−1.56, +5.47]
points, failing the predeclared improvement gate. Shape-edit success changes
7.81% → 7.03%. Unedited-shape preservation changes 60.16% → 58.59%, with interval
[−5.47, +1.56] points, failing the −5-point non-regression margin. Other semantic,
original-accuracy, diversity and parameter checks pass.

KID subset mean is 0.02446 → 0.02435. Full-panel paired delta −0.000155
[−0.000386, +0.000084] passes quality non-regression but does not demonstrate
improvement. Order RMSE 0.12154 → 0.12125 also passes non-regression with an
interval containing zero. The assistant reviewed all 32 fixed seed0/1 paired
cases in eight sheets; visible behavior is very similar and substantial order
sensitivity remains. The review is exploratory, not human validation.

The [final decision](results/decoder-attention-decision.json) rejects the pilot.
The [complete bundle](../checkpoints/decoder-attention-512-32x32-step18000/README.md)
preserves the final checkpoint, raw evaluation panels, quality features, paired
control panels, protocol and visual review. This finite continuation does not
rule out a from-scratch test; it does not justify adopting the extra branch now.
Production architecture and the explicit demo choice remain unchanged.

## Equal mean exposure: 512 images, 32,000 updates

The [prospective protocol](results/stratified-512-exposure-protocol.json) continues
canonical training from the unchanged 512-image 16k checkpoint to 32k. With batch
16, this gives 512,000 examples and 1,000 mean exposures per training image,
matching the demo's 128 images × 1,000 exposures at 8k. Equal exposure requires
four times the demo's total updates and examples; this is not equal compute.

Model, optimizer, sampler and RNG state resume exactly. Training selection,
canonical complete captions, learning rate, architecture and inference remain
unchanged. No AdaGN or inference-time prompt rewriting is introduced. The final
32k checkpoint is selected prospectively, independently of intermediate loss.

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional \
  --resume checkpoints/conditional-stratified-512-32x32-step16000/checkpoint.pt \
  --training-selection experiments/results/stratified-512-selection.json \
  --validation-images 128 --steps 32000 --batch-size 16 --timesteps 100 \
  --base-channels 32 --learning-rate 0.0002 --seed 42 --device cpu --threads 4 \
  --log-every 500 --checkpoint-every 2000 --eval-every 2000 --samples 4 \
  --output data/runs/stratified-512-32000
```

The 16k-to-32k comparison isolates additional training. The demo comparison
changes training data and compute while matching mean exposure. Both use the
frozen validation prompts, generation seeds, attribute probe and paired KID
protocol. Existing duration and demo acceptance thresholds remain unchanged;
both must pass before promotion, followed by assistant visual inspection.
One training seed and reused validation panels limit claims of generalization.


### Completed 512-image training at equal mean exposure

The [32k checkpoint](../checkpoints/conditional-stratified-512-32x32-step32000/README.md)
reaches 1,000 mean exposures per image, matching demo 128/8k. Additional training
from 16k improves KID 0.03294 → **0.01642**, color-edit success 35.16% → **68.75%**,
and original-color accuracy 42.19% → **64.84%**, with paired evidence for all three.
Shape-edit success remains 6.25%. Seed RMSE falls 0.09765 → 0.05386. The frozen
preservation and diversity gates fail, so the demo stays unchanged. This is a
quality/color improvement with unresolved shape control and a diversity tradeoff,
not evidence that more training generally worsens the model. All 32 fixed visual
cases were inspected by the assistant; all 112 tests pass. Full reports, protocol,
raw samples, control features and exact-resume checks are in the checkpoint bundle.


### Current demo selection: explicit user priority

The user subsequently requested replacing the demo with `conditional-stratified-512-32x32-step32000`.
Measured image quality and color control take priority; reduced seed diversity is
secondary. The original failed experimental decisions above remain unchanged.
The demo now uses the final 512-image / 32k checkpoint explicitly, with exact
requested prompt text. Attribute control and preservation are the next priority.
Selection and checkpoint hash are recorded in `experiments/results/demo-selection.json`.

## Short-prompt pilot aborted after supervision audit

The [frozen short-prompt proposal](results/short-prompt-protocol.json) began with
matched 32k-to-34k continuations. The full-caption control completed; the targeted
candidate was interrupted when original-image inspection exposed inconsistent
hair/facial-hair descriptions. No candidate acceptance result is claimed.
The [abort record](results/short-prompt-abort.json) and
[preserved control](../checkpoints/short-prompt-aborted-34000/README.md) document it.
The unused prototype/tests were removed; commit `7809e77` preserves their source.

The [training-image audit](results/hair-label-audit/README.md) reviews 111 hairstyle
IDs and 15 facial-hair IDs. It revises 66 hairstyle descriptions and six facial-
hair descriptions without changing numeric metadata, splits, images or inference.
The training-only vocabulary was regenerated; capacity remains 82 tokens.

The current user-selected demo still produces exactly the same reported seed 42
image. Data-label corrections do not update learned weights. A new prospectively
declared training run must use the corrected captions; do not silently bridge
old caption semantics by weakening strict checkpoint resume checks.

Future quality comparisons must save and match actual prompt text, not just
validation image IDs. `evaluate_quality` now records `prompts`; `compare_quality`
rejects changed or missing prompt text before loading features. Historic reports
remain untouched and cannot be combined with a corrected-caption panel without
reevaluating both models on the same actual requests. The short-request templates
remain in the frozen proposal for future evaluation, not as an accepted policy.

## Corrected-label training: 512 images, 32k from scratch

The [frozen protocol](results/corrected-labels-training-protocol.json) trains the
unchanged network widths/depth on the same 512 train IDs for 32,000 updates,
512,000 examples and 1,000 epochs. Captions use the visually corrected hair and
facial-hair descriptions. No short-caption augmentation or paraphrase policy is
adopted in this run; corrected supervision is evaluated first. The derived train-
only vocabulary shrinks 135 to129, removing 384 embedding parameters. Same seed
therefore does not imply the same initial model weights; this is a data/vocabulary
comparison, not a perfectly matched initial-weight ablation.

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional --conditional \
  --training-selection experiments/results/stratified-512-selection.json \
  --vocab data/prepared/vocab.json --validation-images 128 --steps 32000 \
  --batch-size 16 --timesteps 100 --base-channels 32 --learning-rate 0.0002 \
  --seed 42 --device cpu --threads 4 --log-every 1000 \
  --checkpoint-every 2000 --eval-every 2000 --samples 4 \
  --output data/runs/corrected-labels-512-32000
```

Evaluate the current demo and final candidate again on identical actual corrected
captions and seed panels. Historical KID 0.01642 is not a comparable control for
these changed requests. The fixed short panel includes the exact reported user
prompt at seed 42 and matched hair/beard requests. Promotion requires the frozen
short-compliance, quality and color gates plus visual preservation review. Seed
variation is reported as secondary. No test/OOD evaluation informs selection.


### Corrected-label 32k result

The [final corrected-caption checkpoint](../checkpoints/conditional-corrected-labels-512-32x32-step32000/README.md)
completes 32k updates/1,000 exposures. Matched actual-text KID is 0.01473 versus
0.01643 for the reevaluated current demo; paired interval does not establish a
quality improvement. Color edits are 74.22% versus 69.53%; confidence non-inferiority
is not established. Short beard/hair compliance remains weak and the exact user
request fails. All 32 short and 32 full-edit cases were inspected. The current demo
stays unchanged; correcting labels alone is not evidence of robust short-text
understanding. The corrected-label checkpoint remains available as a clean
starting point for a separately declared short-caption experiment.


### User-selected corrected-caption demo

The user subsequently requested the demo use `conditional-corrected-labels-512-32x32-step32000`.
The checkpoint is now selected explicitly; original failed acceptance reports
remain unchanged. Four complete 18-attribute test prompts and commands are saved
in `docs/demo-prompts.md`, with exact token/metadata records in
`experiments/results/demo-long-prompts.json`. Short-prompt limitations remain.

## Corrected-label training: 1024 images, 500 epochs

The user requested doubling the corrected-caption dataset while reducing epochs.
The [frozen protocol](results/corrected-labels-1024-training-protocol.json) uses the
existing stratified 1024-image train-only selection, retains all baseline512 IDs,
and starts from scratch for 32,000 updates, batch16: 512,000 examples / 500 epochs.
Architecture, optimizer, seed42 and the regenerated train-only 129-token vocabulary
match the corrected-caption512/32k demo. Descriptions remain complete and ordered;
no architecture or caption augmentation is added. This compares data breadth and
per-image exposure at the same total update budget.

Preflight regenerated vocabulary from all 7,757 train captions and checked exact
identity with the baseline vocabulary, 82-token capacity, finite input images,
absence of unknown tokens, train/validation separation and baseline512 inclusion.
A frozen vocabulary copy and protocol are stored in the run directory.

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional --conditional \
  --training-selection experiments/results/stratified-1024-selection.json \
  --vocab data/runs/corrected-labels-1024-32000/vocab.json \
  --validation-images 128 --steps 32000 --batch-size 16 --timesteps 100 \
  --base-channels 32 --learning-rate 0.0002 --seed 42 --device cpu --threads 4 \
  --log-every 500 --checkpoint-every 2000 --eval-every 2000 --samples 4 \
  --output data/runs/corrected-labels-1024-32000
```

Only final32k weights are the declared evaluation candidate; `best.pt` is a
training diagnostic. Evaluate quality, color/shape edits, short hair/beard prompts,
attribute preservation, reordered and OOV prompts against the corrected512 demo.
Actual prompts and edit targets must match between models. Seed diversity is
secondary. No automatic demo promotion or 48k continuation follows from loss.
The training log is `data/runs/corrected-labels-1024-32000/training.log`;
`checkpoint.pt` and `history.json` are saved every 2,000 updates.

### Corrected1024/32k result

The [final bundle](../checkpoints/conditional-corrected-labels-1024-32x32-step32000/README.md)
completes 500 epochs and 512000 examples. KID subset mean improves 0.01473→0.01126;
full-panel paired delta −0.003411 [−0.005068,−0.001867] establishes improvement on
this validation panel. Color edits 74.22%→76.56% pass non-inferiority; shape
preservation during color edits 54.69%→70.31% improves. Original-color confidence,
short-request improvement and visual preservation gates fail. All 32 short,32
preservation and 24 supplementary prompt cases were reviewed. Partial gains do
not resolve short hair/beard requests; the demo remains corrected512. Full data,
features, ratings, provenance and decision are archived.


The user subsequently explicitly selected corrected1024/32k for the demo after reviewing these results. The checkpoint is now used explicitly; the original failed experimental acceptance decision and all short-prompt/preservation limitations remain unchanged.

### Conditioning locale, didascalie brevi

I confronti con teacher/giudice qualificati, didascalie parziali e pesi maggiori
su capelli/colore sono completati. I miglioramenti parziali non risolvono il
prompt breve seed42; i risultati falliti restano conservati. Vedere
`docs/local-attribute-conditioning-full-teachers.md`,
`docs/partial-semantic-conditioning.md` e
`docs/reweighted-semantic-conditioning.md`.

La prova successiva dichiara una CrossEntropy ausiliaria sul testo, solo in
training, contro un controllo identico con coefficiente zero. Il protocollo
è `results/text-semantic-conditioning-protocol.json`, il coordinatore
`text_semantic_conditioning.py` e il documento
`docs/text-semantic-conditioning.md`. Nessuna promozione automatica della demo.

La prova testuale è ora conclusa e fallita; il prototipo eseguibile è archiviato.
Il confronto successivo `noise_semantic_conditioning.py` modifica soltanto il
peso minimo della CE semantica ai livelli di rumore alti. Protocollo e criteri
sono in `results/noise-semantic-conditioning-protocol.json` e
`docs/noise-semantic-conditioning.md`.

La prova sul rumore alto è conclusa e fallita sul caso originale, con guadagni
parziali sugli score automatici. `balanced_semantic_conditioning.py` confronta
ora la CE dei capelli con e senza pesi inversi alle frequenze dei5.000 esempi
train, a parità di tutti gli altri fattori. Vedere
`docs/balanced-semantic-conditioning.md` e il protocollo omonimo in `results/`.

La CE dei capelli bilanciata non supera il controllo ed è archiviata. La prova
`covered_semantic_conditioning.py` confronta ora una copertura deterministica
delle didascalie brevi e dei sinonimi, qualificata prima del training sui soli
5.000 esempi train. Vedere `docs/covered-semantic-conditioning.md` e il protocollo
omonimo in `results/`. Nessun testo di inferenza viene riscritto.

La politica coperta passa l'audit dei testi ma non il controllo generativo.
La diagnosi train-only con etichette dirette nei bias temporali non sostiene
l'adozione di quella struttura al budget testato. `resampled_semantic_conditioning.py`
confronta ora il campionamento uniforme delle290 celle forma/capelli/presenza
di barba con il passaggio mescolato sui medesimi5.000 file; loss e modello sono
identici. Vedere `docs/resampled-semantic-conditioning.md`. I cicli con
ripetizione sono riportati come presentazioni, non come epoche complete.

## Generic short captions and faithful coarse targets

The [completed local pilot](../docs/generic-caption-conditioning.md) compares
covered versus generic variable-subset training at the same budget and seeds.
Long-hair confirmation improves34.38%→84.38% against the selected demo, and
paired512 KID improves0.025630→0.021639. Complete-caption shape/beard regress
and the absolute automatic/visual criteria fail; keep these outcomes separate
from the positive relative decision. Both weights, original frozen sources and
actual-text panels are [archived](../checkpoints/generic-caption-conditioning-pilot/README.md).
The demo remains on the user's explicit selection.
