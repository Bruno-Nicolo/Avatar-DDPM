# Larger-data pilot at 64×64

The four-target overfit test was a diagnostic of memorization, not a representative training set. This pilot increases training to 128 images and validation to 32 at 64×64. It is authorized as a new exploratory experiment even though the earlier four-target gate failed; it does not retroactively relax that gate.

## Fixed protocol

Use the existing balanced-subset selector with seed 42. All 75 training-seen face-color/face-shape pairs receive one or two examples, for 128 total. Randomly select 32 source-validation images with the selector's seeded RNG. Preserve the original train/validation assignments, preprocessing and held-out pairs; test/OOD records are retained unchanged and their pixels are not used. The existing vocabulary is learned from the main training split only and remains fixed. This pilot changes the amount and selection of training/validation data, not architecture, captions, noise objective or sampler.

Train a new width-64 conditional model from scratch, seed 42, 100 diffusion steps, AdamW 2e-4, batch size four, for exactly 2,000 updates (8,000 examples, 62.5 epochs). This initial budget is deliberately bounded and is not an equal-exposure comparison with the four-target model. The larger subset presents each individual image less often. Do not infer a causal benefit of dataset size from models trained for different update counts and evaluated on different subsets.

Evaluate only the final checkpoint. Measure correct versus cycled-caption noise MSE on all 128 training and all 32 validation images with fixed corruptions. Evaluate the archived four-target models on the same 32 validation images for context. Generate both seeds 0 and 1 for the first eight sorted training IDs and first eight sorted validation IDs, fixed before sampling; save every prompt, tensor and grid. This is not nearest-target overfit scoring on a four-target set. No uncalibrated 64×64 attribute probe or KID is used; caption-loss sensitivity and pixel diversity do not measure semantic correctness or image quality.

The [artifact](../checkpoints/conditional-64x64-128-pilot-step2000/README.md) stores the protocol, source selection, checkpoint, diagnostics and evaluation scripts.

## Diagnosis of the previous regression

Before interpreting the wider-data run, compare the 8,000- and 12,000-update four-target models with the exact same corruption tensor, seed 10042, reused at timesteps 0, 9, 29, 49, 69, 89 and 99. Define foreground as the union of the four targets' masks (any RGB channel below 0.98). Reconstruct x0 with the existing diffusion algebra and clip to [-1, 1]. Both JSON and image grids reproduce byte-identically.

| Timestep | Foreground x0 RMSE at 8k | Foreground x0 RMSE at 12k |
| --- | ---: | ---: |
| 0 | 0.0068 | 0.0077 |
| 9 | 0.0215 | 0.0172 |
| 29 | 0.0407 | 0.0323 |
| 49 | 0.1180 | 0.1075 |
| 69 | 0.2826 | 0.2633 |
| 89 | 0.5431 | 0.5595 |
| 99 | 0.6016 | 0.6400 |

The continuation improves intermediate-noise reconstruction but worsens the highest-noise endpoints in this fixed-corruption test. The reverse sampler starts at high noise, so this is a plausible contribution to its worse final samples; it is not a causal demonstration. Both checkpoints remain weak at very high noise, and a teacher-forced corruption is not the sampler's evolving input distribution. Full per-target metrics are retained to avoid hiding uneven changes behind means.

Foreground noise error is higher than background at timesteps 0–69 (roughly 1.7–7.3× across these models), but lower at 89 and 99. With 1,585 of 4,096 pixels in the union foreground, the objective weights foreground and background by pixel count. This confirms uneven errors; it does not establish that loss reweighting would improve reverse-chain samples. No objective or sampler modification was made in this step. The root cause remains unresolved.

## Results

The fixed endpoint completed with 1,286,915 parameters, 8,000 examples seen and 62.5 epochs. CPU training/data time was 460.48 seconds (about 7.7 minutes), with a process peak RSS of 480.91 MiB. Final validation noise MSE was 0.026825, down from 1.040819 at initialization.

| Fixed-corruption noise metric | 128-image pilot, 2k | Four-target model, 8k | Four-target model, 12k |
| --- | ---: | ---: | ---: |
| Correct-caption MSE on the same 32 validation images | 0.026825 | 0.075670 | 0.082022 |
| Cycled-caption MSE on the same 32 validation images | 0.026793 | 0.077694 | 0.084364 |
| Cycled/correct ratio on these validation images | 0.9988 | 1.0267 | 1.0286 |

The pilot's own 128-image training subset has correct-caption MSE 0.021836 and cycled-caption MSE 0.021856 (ratio 1.0009). The helper retains the generic key `validation_images` even when used here on the training dataset; the enclosing `train`/`validation` keys identify the measured split.

The larger-data model denoises these fixed validation corruptions better than both four-target models. This is an exploratory comparison on a shared validation subset, not a controlled estimate of the isolated dataset-size effect: the source IDs, training exposure per image and update count differ. The 32-image subset is too small to support a full-split generalization claim.

Caption cycling has virtually no effect on the pilot's noise prediction. Complete sample grids show blurred mixtures of avatar features; samples for a fixed seed vary little across different captions, on both train and validation prompts. A post-hoc diagnostic quantifies this observation from all 32 saved tensors: mean same-seed RMSE across the 16 prompts is 0.01057 for seed 0 and 0.01499 for seed 1, versus 0.26552 for changing the seed within a prompt (RGB in [0, 1]). These are pixel distances, not semantic-control accuracy or a quality score. This extra diagnostic was added after inspecting the grids; it did not change sample selection, the endpoint or the evaluation budget.

More data improves the observed validation denoising error in this pilot, but acceptable image quality and useful text control have not been demonstrated. The experiment stops at its declared endpoint and does not promote this checkpoint to the main model.

## Continuation to 4,000 updates

The user authorized the bounded continuation to 4,000 total updates. The same 128-image checkpoint was resumed with identical configuration, source IDs, captions, optimizer, sampler and noise objective. The endpoint and starting artifact hashes were recorded before training. The [4,000-update artifact](../checkpoints/conditional-64x64-128-pilot-step4000/README.md) retains every fixed prompt/seed sample and its side-by-side comparison with 2,000 updates.

| Identical 128-image pilot | 2,000 updates | 4,000 updates |
| --- | ---: | ---: |
| Examples seen | 8,000 | 16,000 |
| Epochs | 62.5 | 125 |
| Correct-caption noise MSE, all 128 training images | 0.021836 | 0.016086 |
| Cycled-caption noise MSE, all 128 training images | 0.021856 | 0.016492 |
| Cycled/correct ratio, training | 1.0009 | 1.0253 |
| Correct-caption noise MSE, same 32 validation images | 0.026825 | 0.020637 |
| Cycled-caption noise MSE, same 32 validation images | 0.026793 | 0.021240 |
| Cycled/correct ratio, validation | 0.9988 | 1.0292 |
| Same-seed cross-prompt mean pixel RMSE, seed 0 | 0.01057 | 0.03505 |
| Same-seed cross-prompt mean pixel RMSE, seed 1 | 0.01499 | 0.03916 |
| Same-prompt seed-change mean pixel RMSE | 0.26552 | 0.29855 |
| Cumulative training/data seconds on CPU | 460.48 | 999.87 |
| Process peak RSS, MiB | 480.91 | 585.22 |

The continuation adds 539.38 seconds (about nine minutes) of training/data time. The width and parameter count remain unchanged. Peak RSS is a process high-water mark, including checkpoint restoration; its increase does not imply an architecture change or additional model parameters.

Validation denoising error decreases by about 23%. Cycling captions now raises noise MSE by about 2.5% on training and 2.9% on validation, whereas it had virtually no effect at 2,000 updates. This is evidence of some caption sensitivity on the fixed corruptions, not a semantic-control accuracy score. No confidence intervals or claims about the full validation split are supplied from these 32 images.

Across the identical 16 prompt pairs, pixel sensitivity to the prompt also increases, but remains much smaller than sensitivity to changing the seed. Complete grids show more visible face-like structure and less of the earlier diffuse mixture. Features remain blurred or displaced, backgrounds contain artifacts, and many different captions still produce similar outputs at a fixed seed. These are qualitative observations from all declared samples; they do not establish acceptable image quality or correct color/shape control.

Only the final checkpoint was evaluated. Its validation MSE is 0.020637, slightly worse than the intermediate value 0.020116 at step 3,500; that checkpoint was not substituted. The run stops at 4,000 as declared. The result supports continued learning and a small conditioning signal, but does not justify promoting the model or launching full-split training.

Continuation verification: initial configuration, source IDs and the first 2,000 loss-history entries/batch sizes are unchanged. Replayed training-noise draws reach the exact final generator state. Checkpoint, vocabulary, source hashes, 16,000 examples and sampler epoch 125 are verified. All evaluation metrics and 32 sample tensors reproduce exactly; all four comparison sheets reproduce byte-identically and artifact checksums pass.

![All training prompts 0–3, 2k and 4k](../checkpoints/conditional-64x64-128-pilot-step4000/comparison-train-00-03.png)

![All validation prompts 0–3, 2k and 4k](../checkpoints/conditional-64x64-128-pilot-step4000/comparison-validation-00-03.png)

## Next bounded step

Inspect same-seed, single-attribute prompt edits on fixed validation IDs, keeping the 4,000-update checkpoint unchanged. Change only face color or only face shape in otherwise identical captions, and preserve every generated pair. This isolates responsiveness to a requested attribute more directly than cycling whole descriptions. Pixel differences alone cannot establish that the requested semantic edit occurred; quantitative attribute accuracy requires a separately calibrated 64×64 judge. The current 64×64 smoke probe is not suitable for that purpose. Do this diagnostic before choosing more training or a conditioning intervention. It has not been run.

Original 2,000-update verification:  all 75 pairs have quotas one or two, train/validation IDs remain in their source splits, and held-out records remain unchanged. Two subset-selector tests pass. The selection, diagnostic JSON and diagnostic grids reproduce exactly; checkpoint/manifest/vocabulary, sampler cursor, example counts and fixed sampled tensors are checked. Final evaluation is reproduced and artifact checksums verified.

![Training prompts 0–3, all fixed seeds](../checkpoints/conditional-64x64-128-pilot-step2000/train-samples-00-03.png)

![Validation prompts 0–3, all fixed seeds](../checkpoints/conditional-64x64-128-pilot-step2000/validation-samples-00-03.png)
