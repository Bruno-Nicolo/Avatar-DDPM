# Conditioning-path inspection at 4,000 updates

The text encoder and cross-attention distinguish the frozen color/shape edits, and local gradients reach both. The branch is connected. Ablating attention increases fixed-corruption noise MSE by about 1–3.5%. Useful semantic control remains unproven; the cause of poor samples is not uniquely identified.

High-noise epsilon changes are small relative to predicted noise, but x0 reconstruction amplifies them. At the seed-zero sampler start, color/shape edits change clipped x0 RMS by 0.0470/0.0586 in normalized [-1, 1] units. This does not establish the requested semantic edit or its persistence through the reverse chain.

- `selection.json`: exact prior eight validation cases, captions, attributes and source hashes.
- `protocol.json`: measurement definitions, source/module hashes and explicit retrospective recording.
- `metrics.json`: pooled embedding differences, actual attention/prediction deltas, ablations, x0 deltas, initial-sampler response and local gradients.
- `SHA256SUMS`: artifact checksums.

No checkpoint is copied or modified, no optimizer runs, and no training updates are added. No test/OOD pixels or attribute judge are used. Temporary hooks are removed after each prediction and gradient calculations do not accumulate parameter `.grad` buffers.

```sh
.venv/bin/python -m avatar_diffusion.inspect_conditioning \
  --checkpoint checkpoints/conditional-64x64-128-pilot-step4000/checkpoint.pt \
  --selection checkpoints/conditional-64x64-128-conditioning-path-step4000/selection.json \
  --output data/runs/64x64/reproduced-conditioning-path/metrics.json
```

Repeated output JSON is byte-identical. All 48 tests pass, including observation/ablation cleanup and unchanged weights. The original checkpoint and prompt-edit artifacts retain their checksums. See the [report](../../docs/conditioning-path-64x64.md) for interpretation and limitations.
