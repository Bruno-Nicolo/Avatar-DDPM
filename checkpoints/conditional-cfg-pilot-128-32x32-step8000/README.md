# CFG pilot: image quality and prompt-control tradeoff

This checkpoint trains the original 32×32 noise-prediction DDPM from scratch
for 8,000 updates on the same 128 training images as the current demo candidate.
Every training example keeps its full caption with probability 0.9, or uses
valid BOS/EOS tokens with probability 0.1. The deterministic run uses 12,702
null examples out of 128,000 (9.92%). It has 413,827 parameters and 82 token
positions; CFG adds no learned weights or layers.

## Measured result

The primary predeclared inference setting is guidance 2. On the fixed 512-prompt
validation panel, raw subset KID mean is **0.06279**, versus **0.06922** for the
current demo. Full-panel KID difference is −0.00576, paired prompt-bootstrap
95% interval [−0.00990, −0.00148]. These intervals measure panel variability,
not uncertainty between independent training runs.

On the fixed 16 validation prompts and eight seeds, original color accuracy
is 28.91% versus 22.66%. Its difference interval [−7.81, +20.31] percentage
points includes zero. Successful color edits fall 12.50% → 7.81%, and a shape
edit preserves the judged color in 76.56% versus 85.16% of cases (difference
interval [−16.41, −0.76] points). Guidance 1 and 3 also fail the semantic gate.
No diagnostic scale qualifies for the predeclared confirmation panel.

**This is a saved quality candidate, not the demo replacement.** The current
demo retains the better verified tradeoff for independent prompt edits. CFG
at guidance 2/3 also requires two denoiser predictions per diffusion step.
The original shape judge has known photometric sensitivity; no blind human
geometry review or reliable complete prompt control is claimed. No test/OOD
data was used for selection, and this is a single-seed 128-image pilot.

## Reproduce

Use the CFG wrapper to reproduce guidance 2; the standard conditional sampler
would use guidance 1, whose scores are different. The wrapper checks the saved
training provenance against the experiment source and caches both text contexts.

```sh
.venv/bin/python -m experiments.cfg_ablation evaluate 2 \
  --checkpoint checkpoints/conditional-cfg-pilot-128-32x32-step8000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --ordinary 16 --split validation --output data/runs/cfg-saved-validation
```

The checkpoint contains weights, embedded vocabulary, optimizer, RNG and sampler
cursor. Resume only through `experiments.cfg_ablation train --resume ...`, in a
new output directory with the same training arguments. `experiment.json` records
the exact source hash and protocol. `conditioning-metrics.json` includes complete
primary per-prompt rows; `quality-metrics.json` includes all 512 IDs and seeds.
`guidance-comparison.png` uses the same four fixed full captions and seeds for
the current demo and all three guidance strengths, without cherry-picking.
`runtime-check.json` records finite sampling of the actual 82-token maximum at
all three strengths. It does not establish semantic correctness for that prompt.
`SHA256SUMS` covers the saved files. Full comparisons and the frozen protocol
are under [`experiments/results`](../../experiments/results/).
