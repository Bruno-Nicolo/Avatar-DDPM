# Quality candidate: original architecture, longer pilot training

This is a **128-image pilot**, selected for the demo's better measured image
quality at the user's request. Every model
weight was initialized from scratch; training continued from the 3,000-step
noise control to 8,000 total updates with its optimizer, RNG and sampler restored.
It uses the original U-Net, complete captions, noise objective and 100-step linear
schedule. No rejected attention, projection or velocity extension is included.

The model has 413,827 parameters and 82 token positions. The 192-parameter
difference from the historical demo comes only from the corrected prompt
capacity; extending training adds no parameters or inference operations.

## Validation result

On the fixed 512-prompt quality panel, KID improved from 0.4534 at 3,000 steps
to 0.0692. The saved full-split demo scored 0.1678 on the same prompts and seeds.
The candidate's full-panel KID difference from the demo is −0.0995, paired
prompt-bootstrap interval [−0.1095, −0.0904]. Different training sets and budgets
mean this comparison does not isolate duration; the 3,000/8,000-step comparison
does. This measures Inception feature distributions, not reliable prompt control.

On 16 validation prompts and eight seeds, original color accuracy increased
from 4.69% to 22.66%; successful color edits increased from 0.78% to 12.50%,
gain +11.72 percentage points, paired interval [+2.34, +24.22]. However, original
shape accuracy fell from 16.41% to 11.72%, judged shape preservation after color
edits fell from 95.31% to 60.16%, and seed-change pixel RMSE fell from 0.1970 to
0.0773. The frozen promotion gate failed. The judge also shows photometric
sensitivity on real validation images; this does not establish that generated
shape regressions are harmless. **The demo uses this checkpoint for image quality;
full prompt conditioning is not solved and the semantic gate remains failed.**
Test/OOD were not used for selecting this candidate.

## Files and inference

`checkpoint.pt` contains model, optimizer, RNG, sampler cursor and vocabulary.
Configuration, training metrics, initialization lineage, prompt panel, full
conditioning rows, quality metrics and fixed-seed grids are included. SHA256SUMS
identifies the saved binary and metric artifacts. Paired comparisons are under
[`experiments/results`](../../experiments/results/).

`comparison.png` shows the same four fixed validation captions and seeds at
3,000/8,000 steps, without selecting the best samples. `longest-prompt.json`
and its PNG record successful sampling of the maximum 82-token combination;
this is a runtime check, not evidence of semantic accuracy for that prompt.

Use an exact caption in `sample-prompts.json` or `conditioning-metrics.json`:

```sh
.venv/bin/python -m avatar_diffusion.sample_conditional \
  --checkpoint checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt \
  --prompt 'PASTE_AN_EXACT_CAPTION' --seed 42 \
  --output data/runs/quality-candidate.png
```

The standard loader suffices: only training duration changed. For reproducible
continuation use the shared trainer with the same 128-image subsets, batch 16,
seed 42, four threads, base width 32 and corrected vocabulary. Use a new output
directory and `--resume` this checkpoint; do not overwrite this snapshot.
