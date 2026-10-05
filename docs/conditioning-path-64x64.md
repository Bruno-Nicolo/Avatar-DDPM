# Text-conditioning path at 64×64

The 4,000-update, 128-image model numerically distinguishes the isolated color/shape edits in its text features and cross-attention. Gradients also reach both modules. A disconnected text path is not supported by this diagnostic. The measurements do not establish meaningful attribute encoding or identify a unique cause of the poor generated images.

## Measurement

Use the unchanged checkpoint and the same eight frozen validation cases from the [single-attribute diagnostic](prompt-edits-64x64.md). Observe actual `middle` and `cross_attention` module outputs with temporary forward hooks; verify that observational predictions are tensor-identical to ordinary inference. The pre-attention image features are identical for all caption variants under the same noisy input. Measure the original/color/shape contexts and predictions using one fixed corruption tensor, seed 10042, at timesteps 10, 30, 50, 70, 90 and 99.

For text features, compare the masked mean of valid token embeddings, with cosine similarities retained per prompt. Some edited phrases change token count and positional alignment, so these differences are not pure semantic distances or evidence of a particular learned attribute representation. They do establish that the encoded contexts are not numerically identical.

Cross-attention differences are normalized by the original attention residual RMS; prediction differences are normalized by the original predicted-noise RMS. These are different tensor spaces and denominators, not fractions of signal surviving a pipeline. Temporary ablation sets the actual attention output to zero for one prediction; every hook is removed in a `finally` block. This is an inference intervention on fixed weights, not a trained unconditional control.

Calculate local loss gradients at timesteps 10, 50, 90 and 99 with `torch.autograd.grad`, without an optimizer or accumulated `.grad` buffers. These current gradients do not reconstruct historical training gradients or prove that the text encoder learned semantic control.

Also inspect the true sampler's initial input: Gaussian noise from seed zero, repeated across the eight captions at timestep 99. That input has no known clean-image/noise target; no denoising loss is reported for it. No additional training or full reverse chains are performed in this step. The protocol file is explicitly recorded after the initial measurement; no prospective pass threshold or semantic quality claim is introduced.

## Results

Masked-mean text-feature differences are **14.3% for color** and **12.8% for shape**, relative to the original pooled feature RMS. The attention residual itself is about 18–23% of the pre-attention feature RMS across the measured noise levels.

| Timestep | Attention edit delta / original attention RMS, color | Shape | Prediction edit delta / original prediction RMS, color | Shape | Noise MSE without attention / original MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 27.55% | 30.07% | 0.586% | 0.589% | 1.010 |
| 30 | 38.06% | 28.08% | 0.643% | 0.415% | 1.030 |
| 50 | 46.09% | 25.54% | 0.562% | 0.274% | 1.033 |
| 70 | 20.18% | 21.01% | 0.141% | 0.110% | 1.029 |
| 90 | 16.45% | 19.02% | 0.069% | 0.086% | 1.015 |
| 99 | 16.41% | 18.90% | 0.070% | 0.087% | 1.035 |

The text and attention distinguish edits, but the predicted-noise change is small relative to the noise prediction. Ablation raises fixed-input noise MSE by about 1–3.5%: the branch contributes to denoising, although these teacher-forced inputs remain largely predictable without it. This does not show that removing attention would preserve image quality in a complete reverse chain.

All measured local gradients are finite and nonzero. Token-embedding gradient RMS ranges from about 2e-7 to 1.5e-6; attention output-projection gradient RMS ranges from about 2e-6 to 1.3e-5. Their magnitude is not directly comparable across parameter groups with different dimensions/scales. The encoded-context gradient is also nonzero, and all parameter `.grad` buffers remain empty. The diagnostic rules out a detached context or an entirely disconnected attention branch for these calls, not every possible training bug.

## High-noise interpretation

Small differences in epsilon are not enough to conclude that the downstream decoder suppresses conditioning. At timestep 99, cumulative alpha is about 2.04e-5; x0 reconstruction amplifies an epsilon difference by `sqrt((1-alpha)/alpha)`, about 221.5. The teacher-forced color/shape edits have raw x0 RMS differences **0.157/0.195** and clipped x0 differences **0.0447/0.0580**, measured in normalized [-1, 1] coordinates. They are not directly comparable with the previous RGB [0, 1] sample-distance table without dividing by two.

At the actual seed-zero sampler start, color/shape edits change predicted epsilon RMS by **0.000715/0.000902**, while their clipped x0 estimates differ by **0.0470/0.0586**. The attention residual changes by about 16.3%/18.9% of its original RMS there. These are real numeric responses, not evidence that the requested semantic edits occurred. The earlier complete reverse-chain samples still showed weak final attribute responsiveness.

The supported conclusion is that the text path is connected and reacts to the prompts, while useful semantic control is unproven. The current evidence cannot uniquely assign failure to encoder semantics, decoder reliance on image skips, training exposure, clipping or reverse-chain dynamics. No architecture or loss change is justified as a proven fix from these measurements alone.

## Reverse-chain follow-up

The [complete fixed reverse-chain trace](reverse-chain-64x64.md) is now recorded. All final samples match the previous evaluation exactly. Shape-related numeric reconstruction differences decrease early and remain small; color-related differences partly recover. The initially noisy x0 estimates do not establish a semantic signal being lost at a unique stage. The next proposed controlled intervention uses the existing multiscale FiLM conditioning under the same 64×64 pilot protocol.

## Reproduce

```sh
.venv/bin/python -m avatar_diffusion.inspect_conditioning \
  --checkpoint checkpoints/conditional-64x64-128-pilot-step4000/checkpoint.pt \
  --selection checkpoints/conditional-64x64-128-conditioning-path-step4000/selection.json \
  --output data/runs/64x64/reproduced-conditioning-path/metrics.json
```

The [artifact](../checkpoints/conditional-64x64-128-conditioning-path-step4000/README.md) contains exact cases/source hashes, measurement protocol and all per-prompt, per-level and gradient metrics. Tests confirm observational equivalence, ablation restoration, hook cleanup even on exceptions, nonzero gradients and unchanged weights. The full suite passes 48 tests; repeated metrics are byte-identical, source/checkpoint artifacts are unchanged, and checksums pass.
