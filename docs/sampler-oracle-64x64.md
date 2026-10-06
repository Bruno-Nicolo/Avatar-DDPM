# Independent sampler verification at 64×64

The native 100-step sampler passes an independent Gaussian-posterior check and reconstructs the known single training target with an ideal denoiser for all sixteen seeds. This rules out the tested coefficient and trajectory errors as an explanation for the large single-image failure. It does not fix the trained model or establish general correctness for every schedule, device or data distribution.

## Method

The learned-model failure is reproduced first with the existing checkpoint: seed-zero full RGB RMSE is 0.552271, against the predeclared maximum 0.05. No training or model weights are changed.

The verification computes a reference in float64 from the float32 beta schedule, using Gaussian precision addition rather than copying the production posterior formulas. For step t > 0, the prior for the previous latent has mean sqrt(previous cumulative alpha) times the target and variance v = 1 − previous cumulative alpha. The likelihood contributes precision alpha/beta. Thus the posterior variance is 1 / (1/v + alpha/beta), and its mean weights follow by multiplying this variance by each precision-weighted mean. At t=0 the target is deterministic: clean coefficient one, noisy coefficient zero and variance zero.

The ideal denoiser knows the target and returns epsilon = (current latent − sqrt(cumulative alpha) × target) / sqrt(1 − cumulative alpha). Its cumulative schedule is computed independently in float64. This is an analytic control, not a learned model or an improvement in generation quality.

For seeds 0–15, observe every incoming latent of the unchanged production `DDPM.sample` with a temporary pre-hook. Independently replay the entire posterior chain in float64 using the same float32 Gaussian draws. Compare all 100 incoming states and the final output, initial noise, and final generator state. Hooks are removed on exit. Fixed absolute tolerances are 2e-5 for coefficients and 5e-5 for trajectories in normalized image units. Source hashes and tolerances are saved before the check runs.

## Results

| Quantity | Maximum absolute error |
| --- | ---: |
| Cumulative alpha | 6.966e-8 |
| Posterior clean coefficient | 1.287e-5 |
| Posterior noisy coefficient | 4.434e-6 |
| Posterior variance | 2.244e-8 |
| Complete trajectories, all sixteen seeds | 1.347e-5 |

Initial Gaussian tensors and RNG consumption match exactly for all seeds. The largest final RGB RMSE among the sixteen oracle outputs is 2.162e-6. All sixteen reconstruct the target well within the previous single-image gate. The largest coefficient deviation occurs in the clean coefficient at t=0, where float32 subtraction in 1 − alpha produces a small rounding error. Its size is consistent with the measured oracle residual and is far below the trained model's reconstruction errors. No sampler change is justified by these results.

A final oracle image alone is insufficient: knowing the target can recover it at the last step even after an incorrect earlier trajectory. A fault-injection test doubles the production posterior variance; the oracle endpoint remains accurate, but the coefficient/trajectory check fails. This verifies that the diagnostic detects an error that a final-image-only check would miss.

The suite now passes 51 tests, including nonconstant synthetic targets at both 32×32 and 64×64 and the injected-variance failure. Repeating the real-target check reproduces every metric exactly and all sixteen tensors bit-for-bit. Original single-image artifact hashes remain unchanged.

## Interpretation and next step

Under this schedule, resolution, CPU execution and seed set, the arithmetic and stochastic trajectory agree with the independent reference within float32 precision. Learned high-noise prediction errors remain a viable explanation for the failure; the optimizer, gradient variability, training budget and representation remain unresolved. The single-image reconstruction gate still fails for the learned checkpoint.

The next controlled training experiment should retain the same single target, seed, batch size, 2,000-update budget and reconstruction evaluation, and change only the learning rate (for example 2e-4 to 5e-5). This would test whether smaller optimizer updates improve reconstruction at this endpoint. The [matched learning-rate experiment](single-image-learning-rate-64x64.md) has now completed: LR 5e-5 lowers final full/foreground pixel error but still accepts 0/16 reconstructions. This partial result does not establish a unique architectural cause. Full-split training remains on hold.

## Reproduce

```sh
.venv/bin/python -m avatar_diffusion.verify_sampler \
  --source checkpoints/unconditional-64x64-single-step2000 \
  --output data/runs/64x64/reproduced-sampler-oracle
```

The [artifact](../checkpoints/sampler-oracle-64x64/README.md) contains the fixed source protocol, complete per-seed metrics, all oracle tensors and the learned/oracle comparison.

![Every learned and ideal-denoiser sample](../checkpoints/sampler-oracle-64x64/comparison.png)
