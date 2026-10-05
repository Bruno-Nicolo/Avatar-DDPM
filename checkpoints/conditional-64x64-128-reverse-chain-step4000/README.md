# Fixed reverse-chain trace at 4,000 updates

Observe all 48 original/color/shape generations for the same eight validation cases and two seeds. The production sampler, model weights and seed noise remain unchanged. Every final sample is tensor-identical to the previous prompt-edit artifact.

Numeric prompt response persists through generation. Shape-related clipped x0 differences decrease early and remain small; color-related differences partly recover. Initial x0 estimates are noisy saturated patterns, so their larger differences do not demonstrate correct semantic control that later disappears. Final samples remain poorly controlled and blurred. No unique root cause or semantic accuracy is established.

- `protocol.json`: frozen hashes, cases, steps and unchanged sampler definition, saved before generation.
- `selection.json`: exact original and edited prompts/attributes, source IDs and hashes.
- `trace.pt`: dict with `latent`, `epsilon`, `x0` shaped `[8 cases, 2 seeds, 3 variants, 7 timesteps, 3 channels, 64, 64]`, plus `finals` without the timestep axis. All tensors are float32; variant order is original/color/shape and timesteps are 99, 90, 70, 50, 30, 10, 0.
- `metrics.json`: all mean and per-case/seed x0 differences plus native-unit latent/epsilon differences and exact-final verification.
- `x0-p*-seed*.png`: every original/color/shape reconstruction sequence, with no case selection.
- `SHA256SUMS`: complete artifact checksums.

```sh
.venv/bin/python -m avatar_diffusion.trace_reverse_chain \
  --checkpoint checkpoints/conditional-64x64-128-pilot-step4000/checkpoint.pt \
  --selection checkpoints/conditional-64x64-128-reverse-chain-step4000/selection.json \
  --reference-samples checkpoints/conditional-64x64-128-prompt-edits-step4000/samples.pt \
  --output data/runs/64x64/reproduced-reverse-chain
```

Tests verify unmodified native inference, seed noise, hook cleanup and unchanged weights. All 49 tests pass. Recomputed metrics and a full repeated trace match; all artifact checksums pass. The checkpoint and prior prompt-edit artifact are unchanged. See the [report](../../docs/reverse-chain-64x64.md) for results and the next proposed controlled intervention.
