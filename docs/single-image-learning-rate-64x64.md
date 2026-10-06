# Matched learning-rate check on a single 64×64 image

This experiment tests whether smaller optimizer updates improve the failed single-image unconditional reconstruction, after independent sampler arithmetic and trajectory checks passed. It changes only the learning rate from 2e-4 to 5e-5 and preserves the control's full evaluation.

## Prospective protocol

Train from scratch using the same width-64 U-Net, source image, seed 42, batch one, AdamW settings other than learning rate, 100-step schedule and 2,000-update budget. The original 32 validation IDs remain held out. Initial weights and initial validation loss are unchanged. The hypothesis is that smaller updates improve reconstruction at the fixed endpoint; this is not a claim that excessive learning rate is already established as the cause.

Evaluate only the final checkpoint. Preserve generation seeds 0–15, direct-corruption noise seeds 10042–10057, levels 99/89/69/49/29/9/0 and the existing target foreground mask. The gate remains full RGB RMSE at most 0.05 and foreground RMSE at most 0.10 for at least 12/16 complete generations. These are single-target pixel reconstruction tolerances, not perceptual quality or assignment criteria.

Freeze control checkpoint, diagnostic tensors, metrics and evaluation script hashes before training. Require equal configurations except learning rate, equal source IDs, consumed batch-size histories, sampler cursors and final training-noise generator states. Compare every fixed seed. Do not select intermediate checkpoints, change thresholds or extend the run automatically.

## Results

The intervention reaches exactly 2,000 updates and 2,000 examples. All shared configuration values, source IDs, batch-size history, sampler cursor and training-noise generator state match the control. The saved optimizer itself has the declared learning rate. Training takes 104.49 seconds and peaks at 307.0 MiB RSS; the control took 90.53 seconds and peaked at 340.48 MiB. These local timings are descriptive, not a controlled speed benchmark.

| Measurement | Control, LR 2e-4 | Intervention, LR 5e-5 |
| --- | ---: | ---: |
| Accepted generations | 0/16 | 0/16 |
| Mean final full RGB RMSE | 0.476225 | 0.312189 |
| Mean final foreground RGB RMSE | 0.387979 | 0.332885 |
| Last 100 training updates, noise MSE | 0.024788 | 0.040271 |
| Held-out validation noise MSE | 0.053326 | 0.061835 |
| Direct noise MSE at t=99 | 0.004719 | 0.013488 |
| Direct foreground RMSE at t=99 | 0.582300 | 0.569796 |
| Direct foreground RMSE at t=49 | 0.237184 | 0.270647 |
| Direct foreground RMSE at t=0 | 0.011771 | 0.013838 |

The final full-image reconstruction error decreases by about 34.4%; the foreground error decreases by about 14.2%. The target foreground occupies 907 of 4,096 pixels, so the full-image number can be strongly affected by background changes. All sixteen paired outputs and all direct/native reconstruction grids were inspected. The lower-rate generations have lighter backgrounds and changed coarse structures, but still contain colored pixel noise and fail to reproduce the target's face and sunglasses accurately. Every seed remains outside the unchanged reconstruction tolerances.

Noise-prediction losses are higher at the endpoint, despite smaller final pixel distances. In particular, lower clipped x0 error at t=99 coexists with higher epsilon MSE. Clipping, bias and the full trajectory make these quantities different measurements; no single loss is treated as evidence of successful reconstruction. The held-out validation loss is not a single-target overfit score.

## Decision and next step

The lower learning rate changes reconstruction behavior and partially reduces final pixel error, but it does not solve memorization under this budget. Do not promote the checkpoint to a successful baseline or start full-split training. Preserve both endpoints and the failed gate. A single seed of training and two rates do not identify a unique root cause or an optimal learning rate.

A subsequent bounded continuation can test whether the lower-rate run needs more updates, preserving optimizer/RNG state and all evaluation seeds and thresholds. Its total endpoint must be fixed before continuation. Such a run would test additional training at LR 5e-5; comparing it only with the 2,000-update control would not isolate learning rate. A subsequent [bounded continuation to 8,000 updates](single-image-continuation-64x64.md) reduces the pixel errors further and produces more recognizable samples, but still accepts 0/16 reconstructions. It stops at its predeclared endpoint.

## Verification and artifacts

The repository's 51-test suite remains the tested baseline; this experiment changes no production training or sampling code. The matching guard additionally rejects eight deliberately altered protocol fields. Direct evaluation target/noise tensors match the control exactly. All per-seed distances, gate decisions and level summaries recompute exactly. Direct predictions/noise errors repeat exactly; a native seed-zero trace and uninstrumented sample match the saved tensors. Hook cleanup succeeds on normal and induced-error paths. Replaying all 2,000 training-noise draws reaches the exact saved RNG state. All six PNG grids regenerate byte-exactly, and complete artifact hashes pass.

The [artifact](../checkpoints/unconditional-64x64-single-lr5e-5-step2000/README.md) contains the prospective protocol, final training state, all sixteen samples and trajectories, exact paired comparison and metrics.

![Every paired seed at both learning rates](../checkpoints/unconditional-64x64-single-lr5e-5-step2000/comparison.png)
