# Single-image unconditional reconstruction at 64×64

The single-image diagnostic fails its predeclared reconstruction gate: 0/16 native generations reproduce the training image within the fixed pixel tolerances after 2,000 updates. Low-noise direct reconstructions are accurate, while high-noise reconstructions and complete native chains remain poor. Removing text conditioning and multimodal target ambiguity is insufficient under this run's training conditions.

## Fixed protocol

Train the existing unconditional width-64 U-Net from scratch on `cs10002280131574610864.png`, the first sorted training ID of the previous 128-image pilot. Preserve direct 64×64 preprocessing, seed 42, AdamW 2e-4 and the 100-step scaled-linear diffusion schedule. Use batch one and exactly 2,000 updates, hence 2,000 presentations of this single image. Keep the original 32 held-out validation images. Their loss measures generalization and must not be presented as an overfit reconstruction score.

The prospective protocol fixes the source PNG/manifest hashes, final endpoint, generation seeds 0–15, direct-corruption noise seeds 10042–10057 and observed timesteps 99, 89, 69, 49, 29, 9 and 0. Use one independent Gaussian tensor per direct-corruption seed and reuse it across timesteps. Generate all sixteen complete chains using unchanged `DDPM.sample`; a temporary denoiser hook records the clipped x0 estimates from its actual calls and is removed on success or exception.

Each final sample must have RGB [0,1] full-image RMSE at most 0.05 and target-foreground RMSE at most 0.10. The gate requires at least 12/16 accepted samples. Foreground is any target pixel with an RGB channel below 0.98. These tolerances are diagnostic choices fixed before training, not a perceptual metric or assignment acceptance criterion. The single-target setting cannot use the earlier inter-target matching-radius metric because there is no second target.

Direct-corruption and native-chain inputs are different distributions and different noise streams. Their rows illustrate reconstruction behavior, not paired predictions on identical inputs. Native timestep-zero x0 precedes the sampler's final posterior update; its errors differ slightly from actual final output due to coefficient arithmetic.

This is not a matched causal comparison with the 128-image pilot: the number of training targets, batch size and total update budget differ. No test/OOD pixels, semantic judge, loss/sampler changes, intermediate-checkpoint substitution or automatic extension are used.

## Results

Training takes 90.53 seconds and peaks at 340.48 MiB process RSS. The checkpoint has 1,123,203 parameters and reaches sampler epoch 2,000, cursor zero. Final held-out validation noise MSE is 0.053326; it is not a measure of reconstruction of the selected training image. The last 100 updates have mean training noise MSE 0.024788, and training losses/gradients remain finite.

Means below cover all sixteen independent direct corruptions or all sixteen complete chains. The two groups use distinct inputs.

| Timestep | Direct noise MSE | Direct full RGB RMSE | Direct foreground RMSE | Native x0 full RGB RMSE | Native x0 foreground RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 99 | 0.004719 | 0.670233 | 0.582300 | 0.681188 | 0.589160 |
| 89 | 0.004510 | 0.646925 | 0.562693 | 0.688516 | 0.577942 |
| 69 | 0.005060 | 0.367440 | 0.410134 | 0.620706 | 0.484367 |
| 49 | 0.008532 | 0.145482 | 0.237184 | 0.535841 | 0.427260 |
| 29 | 0.013193 | 0.065177 | 0.114875 | 0.498874 | 0.406922 |
| 9 | 0.034013 | 0.028307 | 0.052844 | 0.483433 | 0.397640 |
| 0 | 0.280388 | 0.007257 | 0.011771 | 0.476225 | 0.387977 |
| Actual final output | — | — | — | 0.476225 | 0.387979 |

All sixteen final samples fail both thresholds. Inspection of every final sample and all four direct/native reconstruction grids confirms colored pixel noise and irregular structures rather than the memorized target. Direct low-noise inputs recover visible target features; the native chains do not reach comparably clean inputs late in generation.

At timestep zero, direct corruption already retains nearly all the source image. Its low reconstruction error alone does not prove that the network can generate structure from pure noise. Conversely, high-noise prediction MSE can look small while x0 error is large: at timestep 99 the schedule magnifies epsilon errors by about 221.5 in normalized image units before clipping. Clipped reconstruction error therefore needs to be inspected alongside noise MSE.

## Interpretation and next step

The failure is observable with one training target, without a text encoder or ambiguous target identity. High-noise reconstruction precision and recovery along native trajectories remain inadequate at this endpoint. This does not prove a particular optimizer, architecture or sampler defect, or that 2,000 batch-one updates suffice for memorization. The result does not justify adding another text-conditioning mechanism or moving directly to full-split training.

Keep the failed endpoint and all diagnostics. The next focused check is analytic reconstruction with an ideal denoiser that knows the single target, through the same native sampler, alongside independent checks of posterior coefficients. This would help separate basic sampling arithmetic from learned prediction errors; an ideal final reconstruction alone would not validate every aspect of the sampler. The [independent sampler verification](sampler-oracle-64x64.md) has now passed: all sixteen oracle outputs reconstruct the target, every trajectory agrees with the independent posterior reference, and a deliberately incorrect variance is detected. The learned-model failure remains unresolved. Subsequent training changes should remain on this single-target task under a separately fixed protocol.

## Verification

The 49-test suite passes. All sample/trace dimensions and finite values pass. Every final distance, gate decision and direct/native level summary recomputes exactly from saved tensors. All direct predictions and per-seed noise errors repeat exactly. Native seed-zero tracing reproduces the saved trajectory and final tensor, and uninstrumented sampling yields the identical final tensor. Hook cleanup is verified on success and induced exceptions. Replaying the 2,000 training-noise draws reaches the exact checkpoint generator state. Every one of the five PNG grids regenerates byte-exactly; full artifact checksums pass.

The [artifact](../checkpoints/unconditional-64x64-single-step2000/README.md) retains the prospective protocol, final model/training evidence, all sixteen samples, all direct/native reconstructions, metrics and executable evaluation.

![All sixteen final samples](../checkpoints/unconditional-64x64-single-step2000/samples.png)
![Direct and native reconstructions, seeds zero through three](../checkpoints/unconditional-64x64-single-step2000/reconstruction-seeds-00-03.png)
