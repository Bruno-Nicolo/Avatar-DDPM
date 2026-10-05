# Single-image unconditional reconstruction at 64×64

This diagnostic trains the existing unconditional width-64 model from scratch on the first sorted training image in the 128-image pilot manifest. Training uses exactly 2,000 updates, batch one, seed 42, AdamW 2e-4 and the existing 100-step scaled-linear schedule. The original 32 validation images remain held out; their loss is not a single-target reconstruction score.

The prospective `protocol.json` fixes sixteen native generation seeds, sixteen independent direct-corruption noise seeds, seven observed levels and a pixel reconstruction gate. A sample passes when full RGB RMSE is at most 0.05 and target-foreground RGB RMSE is at most 0.10. At least 12/16 must pass. These are diagnostic tolerances fixed before training, not perceptual quality or assignment thresholds.

```sh
.venv/bin/python -m avatar_diffusion.train \
  --manifest checkpoints/unconditional-64x64-single-step2000/manifest.json \
  --images 1 --steps 2000 --batch-size 1 --base-channels 64 --timesteps 100 \
  --samples 2 --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-unconditional-single

PYTHONPATH=. .venv/bin/python checkpoints/unconditional-64x64-single-step2000/evaluate.py
```

- `protocol.json`, `manifest.json`: prospective selection, budget, source hashes and tolerances.
- `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log`, `validation-samples.png`: final training evidence.
- `evaluate.py`: fixed-target direct corruption and observation of unchanged `DDPM.sample` through a temporary hook.
- `diagnostic.pt`: target `(3,64,64)`, noise and finals `(16,3,64,64)`, direct/native clipped x0 `(16,7,3,64,64)`.
- `diagnostic-metrics.json`: all reconstruction distances, gate decisions, per-level direct noise MSE and direct/native reconstruction RMSE.
- `samples.png`: every final sample in seed order.
- `reconstruction-seeds-*.png`: every seed/noise at all recorded timesteps, with direct and native rows.
- `verification.json`, `SHA256SUMS`: repeatability checks and complete archive hashes.

The Gaussian direct-corruption tensor for each noise seed is reused at every timestep. Native chains use their own evolving latents and noise streams. The two rows are not paired identical sampler inputs. Native timestep-zero x0 precedes the final posterior update.

The final diagnostic accepts 0/16 samples. Mean final full/foreground RGB RMSE is 0.476225/0.387979. Low-noise direct reconstructions retain the target, while high-noise and complete native generations remain poor. Training stops at the declared endpoint.

See the [report](../../docs/single-image-overfit-64x64.md).

![All final samples](samples.png)

![Direct/native reconstruction seeds 0–3](reconstruction-seeds-00-03.png)

![Direct/native reconstruction seeds 4–7](reconstruction-seeds-04-07.png)

![Direct/native reconstruction seeds 8–11](reconstruction-seeds-08-11.png)

![Direct/native reconstruction seeds 12–15](reconstruction-seeds-12-15.png)
