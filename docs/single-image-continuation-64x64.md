# Bounded continuation of the single-image 64×64 model

This experiment tests whether additional training at learning rate 5e-5 improves the single-image reconstruction that failed after 2,000 updates. It resumes that exact checkpoint to a predeclared endpoint of 8,000 total updates, adding 6,000 updates without changing the model, data, optimizer settings or evaluation.

## Fixed protocol

Restore model weights, optimizer moments, sampler cursor and RNG state using the existing trainer. Keep the same single training image, 32 held-out validation images, width 64, batch one, seed 42, 100-step schedule and AdamW learning rate 5e-5. The archived initial checkpoint, diagnostic tensors, metrics and evaluator are hashed before continuation.

Retain every original history entry and verify all shared configuration/data values. Replay the 6,000 additional training-noise draws from the saved generator state and require the final state to match. The endpoint must contain 8,000 examples and sampler epoch 8,000 with cursor zero.

Evaluate only the 8,000-update endpoint using generation seeds 0–15 and the same sixteen direct-corruption tensors at timesteps 99, 89, 69, 49, 29, 9 and 0. The reconstruction gate still requires full RGB RMSE at most 0.05 and foreground RMSE at most 0.10 for at least 12/16 generated images. Preserve every sample and all direct/native reconstruction grids. No best-validation substitution or further automatic extension is allowed.

This compares two training budgets at the same learning rate. It does not isolate learning rate relative to the separate 2e-4 checkpoint, and held-out validation loss is not the single-target reconstruction objective.

## Results

The fixed 8,000-update endpoint is reached. All original loss, batch, log and validation history entries are preserved. The first resumed loss independently recomputes exactly from the 2,000-update checkpoint. Configuration and selected IDs match, optimizer learning rate stays at 5e-5, and the additional noise draws reach the exact final generator state.

Cumulative training time is 402.27 seconds, including the initial 104.49 seconds; continuation adds 297.78 seconds. Continuation process peak RSS is 351.73 MiB. These are local runtime observations, not a controlled benchmark.

| Measurement | 2,000 updates | 8,000 updates |
| --- | ---: | ---: |
| Accepted final reconstructions | 0/16 | 0/16 |
| Mean final full RGB RMSE | 0.312189 | 0.188476 |
| Mean final foreground RGB RMSE | 0.332885 | 0.279793 |
| Last 100 training updates, noise MSE | 0.040271 | 0.009051 |
| Held-out validation noise MSE | 0.061835 | 0.074028 |
| Direct noise MSE at t=99 | 0.013488 | 0.002491 |
| Direct foreground RMSE at t=99 | 0.569796 | 0.569894 |
| Direct foreground RMSE at t=49 | 0.270647 | 0.179858 |
| Direct foreground RMSE at t=0 | 0.013838 | 0.010619 |

Full-image error falls about 39.6% and foreground error about 15.9%, but no sample passes the unchanged gate. Inspection of all sixteen pairs shows a visible improvement: the later samples have cleaner backgrounds and more recognizable hair, face and sunglasses. Many remain blurred, displaced, distorted or incomplete, with substantial variation between seeds. Improved appearance is not successful single-target memorization.

The complete 8,000-update direct/native diagnostic is:

| Timestep | Direct full RGB RMSE | Direct foreground RMSE | Native x0 full RGB RMSE | Native x0 foreground RMSE |
| --- | ---: | ---: | ---: | ---: |
| 99 | 0.609693 | 0.569894 | 0.623405 | 0.575353 |
| 89 | 0.540808 | 0.532796 | 0.582260 | 0.546931 |
| 69 | 0.258827 | 0.374038 | 0.373686 | 0.397134 |
| 49 | 0.105255 | 0.179858 | 0.247845 | 0.322664 |
| 29 | 0.042370 | 0.074385 | 0.216623 | 0.301078 |
| 9 | 0.018169 | 0.034115 | 0.196195 | 0.285107 |
| 0 | 0.005844 | 0.010619 | 0.188478 | 0.279793 |

All rows average sixteen fixed noises or generation seeds. Native timestep-zero x0 precedes the final posterior update. Direct-corruption and native inputs differ, so these values are not paired predictions on identical inputs.

The large improvement in high-noise epsilon MSE does not translate to a comparable improvement in clipped x0 foreground error at t=99. Error amplification and clipping still matter. Better late direct reconstructions coexist with poor native endpoints, and held-out validation loss worsens. This endpoint supports neither a claim of generalization nor a claim that another unrestricted extension will solve the failure.

## Decision and next diagnostic

Stop at 8,000 as declared; keep the failed gate and all samples. More training helped the fixed single-target run, but did not make it reliable. Full-split training remains on hold.

Before another training change, a focused diagnostic can replace predictions only during an initial high-noise portion of the native chain with the already-verified target oracle, then hand the chain back to the frozen learned model. Fixed cutoffs and all sixteen seeds would test whether a corrected early trajectory lets the learned later steps reconstruct the target. This uses privileged target knowledge and would be a diagnostic, not a usable generation method or quality improvement. It has not been run and cannot by itself prove a unique training defect.

## Verification and artifacts

The production training/sampling code remains unchanged from the 51-test baseline. The continuation guard rejects eight altered lineage fields. All final distances, gate decisions and direct/native level summaries recalculate exactly from saved tensors. Direct predictions and noise errors repeat exactly. The seed-zero trace matches its saved tensors and uninstrumented generation; hook cleanup succeeds on normal and induced-error paths. Replaying all 8,000 training-noise draws from seed 42 independently matches the final checkpoint state. Target and direct-corruption tensors match the 2,000-update evaluation exactly. All six grids regenerate byte-exactly and full artifact checksums pass.

The [artifact](../checkpoints/unconditional-64x64-single-lr5e-5-step8000/README.md) contains the frozen continuation protocol, final checkpoint, complete history and every evaluated sample/trajectory.

![All sixteen paired samples at 2,000 and 8,000 updates](../checkpoints/unconditional-64x64-single-lr5e-5-step8000/comparison.png)
