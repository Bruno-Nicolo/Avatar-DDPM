# Single-image low-learning-rate continuation to 8,000 updates

Resume the exact 2,000-update checkpoint for 6,000 additional updates at learning rate 5e-5. Restore model, optimizer, sampler and RNG state. Keep every training and evaluation setting and the fixed sixteen-seed reconstruction gate.

```sh
.venv/bin/python -m avatar_diffusion.train \
  --manifest checkpoints/unconditional-64x64-single-lr5e-5-step8000/manifest.json \
  --resume checkpoints/unconditional-64x64-single-lr5e-5-step2000/checkpoint.pt \
  --images 1 --steps 8000 --batch-size 1 --base-channels 64 --timesteps 100 \
  --learning-rate 0.00005 --samples 2 --device cpu --threads 4 \
  --log-every 100 --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-single-step8000

PYTHONPATH=. .venv/bin/python checkpoints/unconditional-64x64-single-lr5e-5-step8000/evaluate.py
```

`protocol.json` freezes source/control hashes, total budget and unchanged thresholds. `evaluate.py` preserves the prior diagnostic in this experiment snapshot and verifies exact configuration/data equality, history prefixes and replayed training-noise consumption before evaluating the final endpoint.

Training evidence is in `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log` and `validation-samples.png`. The full history includes the original 2,000 updates, while `training.log` records only the continuation. Training time in `metrics.json` is cumulative across both segments.

`diagnostic.pt` contains the target, sixteen direct-corruption tensors, every recorded direct/native reconstruction and all sixteen final samples. `diagnostic-metrics.json` contains every gate decision and per-level metric. `comparison.png` pairs all original 2,000-update samples with their 8,000-update counterparts; the other five grids retain all final samples and reconstruction levels. `verification.json` and `SHA256SUMS` record repeatability and integrity.

See the [report](../../docs/single-image-continuation-64x64.md).

Final outcome: 0/16 accepted reconstructions. Mean full/foreground RGB RMSE improves from 0.312189/0.332885 to 0.188476/0.279793. All samples remain outside the fixed gate; training stops at 8,000.

![All paired final samples](comparison.png)
