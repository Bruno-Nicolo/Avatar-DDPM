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

.venv/bin/python -m experiments.compare_caption_ablation \
  data/runs/caption-ablation-full-evaluation/metrics.json \
  data/runs/caption-ablation-visible-evaluation/metrics.json \
  --output data/runs/caption-ablation-comparison.json
```

Training and evaluation use new output directories; they do not overwrite
existing experiment protocols. `experiment.json` preserves the complete command
arguments and the experiment source hash. Checkpoint, manifest, judge and
sampling protocol hashes are preserved in evaluation results. Run times of
training arms that overlap on the same CPU cannot establish a speed improvement.
The comparison also requires matching training-configuration hashes, update
counts and examples seen; original-prompt accuracy must meet its non-regression
margin as well as the edit metrics.
