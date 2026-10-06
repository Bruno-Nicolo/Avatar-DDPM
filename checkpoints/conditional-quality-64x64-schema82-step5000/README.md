# Quality and diversity evaluation: 64×64 schema82, 5,000 updates

Fixed-checkpoint evaluation on the exact 256 ordinary and 256 compositional-OOD IDs/seeds from the historical 32×32 quality benchmark. OOD contains 128 sources per withheld pair. The schema82 encoder supports every structured test/OOD caption; no input-length exclusion is needed. See the [report](../../docs/quality-schema82-64x64.md) for results and interpretation.

The pretrained Inception weights are used only for evaluation, with the existing KID configuration (50 subsets of 100, seed 42). Same source IDs do not isolate resolution effects: model size, exposure and preprocessing differ. This benchmark has been inspected before and is exploratory. Neither KID nor pixel diversity measures semantic correctness.

From the repository root:

```sh
TORCH_HOME=data/runs/torch-cache PYTHONPATH=. \
  .venv/bin/python checkpoints/conditional-quality-64x64-schema82-step5000/evaluate.py
PYTHONPATH=. .venv/bin/python checkpoints/conditional-quality-64x64-schema82-step5000/render_ood_second_pair.py
PYTHONPATH=. .venv/bin/python checkpoints/conditional-quality-64x64-schema82-step5000/verify.py
```

The evaluator loads the separately archived training checkpoint, whose hash is recorded in `protocol.json`. KID PNGs live under `data/runs/64x64/conditional-quality-schema82-step5000/`. Rerunning reuses them and updates generation timing/count metadata accordingly. Use a fresh run directory for regeneration; no integrity audit of reused KID PNGs is performed.

- `protocol.json`: fixed checkpoint, source hashes, full input coverage and exact historical selections.
- `test-kid.json`, `compositional_ood-kid.json`, `*-selection.json`: distribution scores and matched records.
- `*-examples.png`: every first-sixteen declared source/generated pair per split.
- `diversity/`: all sixteen ordinary prompts at all eight seeds, metrics and complete/split grids.
- `evaluate.py`, `verify.py`, logs, `verification.json`, `SHA256SUMS`: reproduction and checks.

The 32×32 benchmark and the earlier 64×64 one-thousand-update run are different trained models. Their metrics provide context, not a controlled resolution or training-duration effect. No production source is changed in this evaluation step.

Completed results: ordinary KID **0.213814 ± 0.010716** and OOD KID **0.219826 ± 0.010972**, where ± denotes subset standard deviation, not a confidence interval. All 512 KID images were newly generated. Diversity covers 16 prompts × 8 seeds: mean pairwise pixel RMSE **0.188355**, minimum pair **0.105107**. The fixed second-pair OOD sheet covers indices 128–143; `example-policy-amendment.json` records its addition before the OOD score was received.

Verification passes exact historical selection/settings matching, all structured-caption coverage, frozen source/checkpoint/training-artifact hashes and exact regeneration of the first prompt's eight-seed diversity distances. Full KID features and the other fifteen diversity prompts are not independently recomputed. All declared visual sheets were inspected. The report retains limitations and generation costs. `SHA256SUMS` seals every file in this artifact except itself.
