# Single-attribute prompt edits at 64×64

The 128-image model at 4,000 updates responds only weakly to isolated face-color and face-shape edits. The earlier 2.9% loss increase when cycling entire captions does not demonstrate control of these two attributes. This diagnostic changes no model weights and adds no training updates.

## Fixed protocol

Use the archived 4,000-update checkpoint and its unchanged 128-train/32-validation manifest. Select the same first eight sorted validation IDs used in the pilot. For each ID and seed 0 or 1, generate the original full caption, a caption changing only `face_color`, and a caption changing only `face_shape`: 48 images total, 16 comparisons per attribute. Freeze selection before generation; preserve every tensor and every pair.

For color, select the largest absolute metadata-index difference among alternatives whose color/shape pair is present in training. For shape, choose the first training-seen alternative in cyclic offsets 3, 4, 5, 6, 1, 2; numeric shape distance is not a perceptual distance. Every other attribute and the seed stay fixed. Original and edited captions use the checkpoint vocabulary without truncation or substitutions.

Original prompts cover six face-color values and five face-shape values. This sample does not cover every class or estimate population-wide control. Test/OOD pixels are not used. Training source images provide three references per shape and one reference per color, with source hashes saved for inspection. No attribute judge is used; the current 64×64 smoke probe is uncalibrated.

Compare each edited image with its same-seed original using RGB pixel RMSE in [0, 1]. Also report the seed-zero/seed-one difference under the unchanged original caption. Separately, reuse one fixed corruption tensor (seed 10042) over the eight real validation targets at diffusion timesteps 10, 30, 50, 70 and 90. Compare noise MSE under original versus one-field-edited captions. These are responsiveness diagnostics, not semantic accuracy or image-quality scores; no quality pass threshold is imposed.

## Results

| Same eight validation prompts | Color edit | Shape edit | Seed change |
| --- | ---: | ---: | ---: |
| Mean generated-image pixel RMSE | 0.015821 | 0.007043 | 0.296643 |
| Mean fixed-corruption noise MSE | 0.011982 | 0.011958 | — |
| Edited/original noise-MSE ratio | 1.00268 | 1.00067 | — |

Original-caption mean noise MSE is 0.011950. Changing only color raises this by about 0.27%; changing only shape raises it by about 0.067%. These means use the five fixed noise levels, unlike the full-validation caption-cycling test, so they should not be treated as the same metric or directly compared by effect size across protocols.

The same-seed color and shape edit distances are about 5.3% and 2.4% of the seed-change distance. The seed comparator is not an acceptance threshold or a required effect magnitude. Small distances do not by themselves prove the absence of a localized correct edit, and large distances would not prove correctness.

All four grids show the same blurred, poorly localized structures across the original and edited captions. Color variants produce slight changes in pixels, but there is no clear, consistent requested skin-color change across the fixed cases. Shape variants leave very similar, poorly readable outlines. Exact seven-class face-shape assignments are not reliable on these samples; no visual correctness percentage is reported. The result does not establish usable semantic control.

The diagnostic narrows the next issue: continued denoising improvements and sensitivity to whole captions have not yielded clear control of the two required attributes. Before another training extension or architecture change, inspect the learned text-conditioning path with fixed images/noise: text-encoder gradients and the contribution of cross-attention under single-attribute edits. That would distinguish an almost-unused conditioning signal from a signal reaching the denoiser but failing to produce the requested samples. The subsequent inspection is linked below; the root cause remains unresolved.

## Reproduce and inspect

```sh
.venv/bin/python -m avatar_diffusion.evaluate_prompt_edits \
  --checkpoint checkpoints/conditional-64x64-128-pilot-step4000/checkpoint.pt \
  --manifest checkpoints/conditional-64x64-128-prompt-edits-step4000/manifest.json \
  --output data/runs/64x64/prompt-edits-step4000
```

The [artifact](../checkpoints/conditional-64x64-128-prompt-edits-step4000/README.md) contains the predeclared protocol, exact prompts/attributes, source hashes, all 48 tensors, all paired grids, references and metrics. Originals reproduce the previous pilot's eight validation prompts and both seeds exactly. The new selector test verifies one-field changes, seen-pair restrictions, deterministic selection and absence of test/OOD metadata access. The full suite passes 47 tests. Every distance is recalculated from saved tensors; repeat evaluation reproduces JSON, tensors and images exactly, and artifact checksums pass.

![All original/color/shape pairs, seed 0, cases 0–3](../checkpoints/conditional-64x64-128-prompt-edits-step4000/pairs-seed0-00-03.png)
![All original/color/shape pairs, seed 1, cases 0–3](../checkpoints/conditional-64x64-128-prompt-edits-step4000/pairs-seed1-00-03.png)


The subsequent [text-path inspection](conditioning-path-64x64.md) confirms non-identical text/attention features and nonzero local gradients. It does not support a disconnected branch or establish a unique root cause. The high-noise x0 transformation amplifies small epsilon changes, so a complete reverse-chain trace is proposed before selecting an intervention.
