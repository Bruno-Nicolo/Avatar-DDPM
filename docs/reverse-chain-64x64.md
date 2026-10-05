# Reverse-chain response to isolated prompt edits

Tracing the fixed 4,000-update checkpoint confirms that color/shape edits produce numeric differences throughout generation, but does not reveal a single point where an otherwise meaningful semantic response disappears. Shape-related reconstruction differences decrease during the early part of the chain and remain small later. Color-related differences partly recover. The final outputs remain poorly readable and weakly controlled by text.

## Protocol

Use the same frozen eight validation cases, seeds 0–1 and original/color/shape captions: all 48 complete trajectories. The production `DDPM.sample` implementation is unchanged. A temporary denoiser forward hook observes its actual calls and records the incoming latent, predicted epsilon and clipped x0 at timesteps 99, 90, 70, 50, 30, 10 and 0. Remove the hook even on exceptions. Do not copy or replace the sampler.

Each variant resets its generator to the same seed, so it receives identical initial noise and the same stochastic noise draws. Original and edited chains subsequently have different input states. Epsilon differences therefore mix prompt response and response to the divergent latent; unlike the previous fixed-input diagnostic, they cannot isolate a direct text effect.

Checkpoint and frozen selection hashes are checked. The protocol is saved before generation, and all final tensors must match the earlier prompt-edit evaluation exactly or the trace fails. No training updates, guidance, loss changes, test/OOD pixels or attribute judge are used. The initial latent is unbounded Gaussian noise; only clipped x0 and final-image differences are reported as RGB [0, 1] distances.

## Results

Means cover all 16 same-seed comparisons per attribute. Epsilon/latent quantities in the artifact retain their native units; this table uses RGB RMSE for clipped x0 estimates.

| Timestep | Color-edit x0 RMSE | Shape-edit x0 RMSE | Original-caption seed-change x0 RMSE |
| --- | ---: | ---: | ---: |
| 99 | 0.022750 | 0.025761 | 0.656363 |
| 90 | 0.014876 | 0.016659 | 0.621555 |
| 70 | 0.008199 | 0.006961 | 0.483856 |
| 50 | 0.014633 | 0.006441 | 0.332137 |
| 30 | 0.014357 | 0.005989 | 0.289519 |
| 10 | 0.015395 | 0.006805 | 0.299262 |
| 0 | 0.015821 | 0.007043 | 0.296639 |
| Actual final output | 0.015821 | 0.007043 | 0.296643 |

All 48 final tensors are bit-identical to the saved originals/edits. The timestep-zero x0 estimate precedes the sampler's final posterior update, so its seed-change distance differs slightly from the actual final output due to coefficient arithmetic. Both are retained rather than treating them as exactly the same tensor.

At step 99, the variants have identical incoming latents. Those latents diverge gradually: mean color/shape latent RMS differences reach 0.031528/0.014024 at step 0. The chains neither remain identical nor reset to identical states. For shape, the clipped x0 difference falls from about 0.0258 at 99 to 0.0070 at 70 and finishes around 0.0070. Color falls early, then recovers to about 0.0158. These averages are descriptive; there is no predefined required effect magnitude or semantic pass threshold.

The initial clipped x0 estimates are largely noisy, saturated patterns, not recognizable attribute-controlled faces. Their larger numeric edit differences do not prove that a correct semantic signal exists initially and is then lost. Face-like structures become more visible around step 50, but the three variants remain similar within each seed through the final image. All 16 case/seed grids are preserved, including cases that differ from these examples.

The combined diagnostics establish a connected, differentiable text path and numeric responsiveness at each measured stage. They do not establish usable color/shape control, identify a sampler bug or prove a unique architecture defect. Teacher-forced and reverse-chain inputs also differ, so their metrics should not be merged into one causal claim.

## Follow-up controlled intervention

Test the existing `multiscale-film` model at the same 64×64 resolution, base width 64, full captions, 128/32 source IDs, batch size, seed, optimizer and 4,000-update budget. This changes text injection at the full/half-resolution residual blocks while retaining quarter-resolution attention. Train that variant from scratch and use the frozen attention-only checkpoint as the control; do not resume it with a different architecture.

The unchanged image skip paths and weak final text control motivate testing more direct conditioning at the decoder; these observations do not prove it will improve samples. Earlier FiLM pilots at 32×32 with different data/caption conditions did not establish shape control. Reuse that existing implementation instead of adding another conditioning mechanism, preserve the same fixed samples, and compare denoising and complete grids without semantic accuracy claims from the uncalibrated 64×64 probe. The [matched 64×64 FiLM experiment](conditioning-film-64x64.md) has now completed at 4,000 updates. It slightly reduces validation MSE but does not establish a useful quality or semantic-control improvement; all paired results are retained.

## Reproduce

```sh
.venv/bin/python -m avatar_diffusion.trace_reverse_chain \
  --checkpoint checkpoints/conditional-64x64-128-pilot-step4000/checkpoint.pt \
  --selection checkpoints/conditional-64x64-128-reverse-chain-step4000/selection.json \
  --reference-samples checkpoints/conditional-64x64-128-prompt-edits-step4000/samples.pt \
  --output data/runs/64x64/reproduced-reverse-chain
```

The [artifact](../checkpoints/conditional-64x64-128-reverse-chain-step4000/README.md) retains protocol, exact selection, all recorded float32 tensors, metrics and all grids. The suite passes 49 tests, including unchanged native sampling, exact initial noise, hook cleanup and unchanged model weights. Metrics are recalculated from saved tensors, repeated traces reproduce exactly, and artifact/source checksums pass.

![Case 0, seed 0: original/color/shape over the reverse chain](../checkpoints/conditional-64x64-128-reverse-chain-step4000/x0-p0-seed0.png)
![Case 0, seed 1: original/color/shape over the reverse chain](../checkpoints/conditional-64x64-128-reverse-chain-step4000/x0-p0-seed1.png)
