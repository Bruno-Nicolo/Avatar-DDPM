# Matched single-image learning-rate intervention

Train the same unconditional width-64 model from scratch on the same single image and seed, changing only AdamW learning rate from 2e-4 to 5e-5. Keep batch one, 100 diffusion steps and 2,000 updates. The prospective protocol freezes all source/control hashes and the existing sixteen-seed reconstruction gate.

```sh
.venv/bin/python -m avatar_diffusion.train \
  --manifest checkpoints/unconditional-64x64-single-lr5e-5-step2000/manifest.json \
  --images 1 --steps 2000 --batch-size 1 --base-channels 64 --timesteps 100 \
  --learning-rate 0.00005 --samples 2 --device cpu --threads 4 \
  --log-every 100 --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-single-low-lr

PYTHONPATH=. .venv/bin/python checkpoints/unconditional-64x64-single-lr5e-5-step2000/evaluate.py
```

`evaluate.py` preserves the previous diagnostic implementation in this experiment snapshot and adds exact matching checks and a complete paired comparison. Before evaluation it rejects any configuration difference other than the learning rate, differing source IDs, update/batch histories, sampler cursor or final training-noise generator state. It also checks that direct-corruption noise and target tensors match exactly.

Training evidence is in `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log` and `validation-samples.png`. The unchanged pilot manifest still lists 128 training IDs; `--images 1` and the saved checkpoint select only its first sorted training image. All 32 validation images remain held out.

`diagnostic.pt` retains target, sixteen fixed direct-corruption tensors, all direct/native clipped x0 estimates and all sixteen generated samples. `diagnostic-metrics.json` stores all distances and decisions; `comparison.png` shows every control/intervention pair. The other five grids retain all final samples and all recorded reconstruction levels. `verification.json` and `SHA256SUMS` record repeatability and integrity checks.

See the [report](../../docs/single-image-learning-rate-64x64.md).

Final outcome: 0/16 accepted reconstructions. Mean final full/foreground RGB RMSE changes from 0.476225/0.387979 to 0.312189/0.332885. The partial reduction does not pass the fixed gate. No continuation is launched.

![Every paired final sample](comparison.png)
