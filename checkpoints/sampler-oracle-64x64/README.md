# Ideal-denoiser sampler verification

The existing native sampler reconstructs the single target for all sixteen seeds when supplied with analytic epsilon predictions. Every intermediate latent agrees with an independently derived float64 Gaussian posterior chain within 5e-5 normalized units. Maximum final RGB RMSE is 2.162e-6. The learned checkpoint still fails its reconstruction gate.

- `protocol.json`: fixed source hashes, seeds, schedule and numerical tolerances.
- `metrics.json`: coefficient deviations, every seed's trajectory/endpoint errors and RNG checks.
- `samples.pt`: all sixteen ideal-denoiser outputs, shape `(16, 3, 64, 64)`.
- `comparison.png`: all learned/oracle pairs beside the target.
- `render.py`: regenerates the complete comparison from frozen tensors.
- `verification.json`, `SHA256SUMS`: repeatability checks and artifact integrity.

```sh
.venv/bin/python -m avatar_diffusion.verify_sampler \
  --source checkpoints/unconditional-64x64-single-step2000 \
  --output checkpoints/sampler-oracle-64x64
PYTHONPATH=. .venv/bin/python checkpoints/sampler-oracle-64x64/render.py
```

The independent posterior uses Gaussian precision addition. A fault-injection test verifies that a wrong variance is caught even when the oracle endpoint is correct. No training updates or production sampler changes are made. See the [report](../../docs/sampler-oracle-64x64.md).

![All sixteen learned/oracle pairs](comparison.png)
