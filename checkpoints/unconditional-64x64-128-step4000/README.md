# Unconditional 128-image control at 64×64

Train the existing unconditional width-64 U-Net from scratch for 4,000 updates on the same pilot IDs, seed, optimizer, batch size and diffusion schedule. The prospective protocol fixes sixteen unique evaluation seeds and the corresponding conditional prompts before training.

```sh
.venv/bin/python -m avatar_diffusion.train \
  --manifest checkpoints/unconditional-64x64-128-step4000/manifest.json \
  --steps 4000 --batch-size 4 --base-channels 64 --timesteps 100 \
  --samples 2 --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-unconditional-128

PYTHONPATH=. .venv/bin/python checkpoints/unconditional-64x64-128-step4000/evaluate.py
```

Evaluation uses the archived checkpoint and both frozen conditional checkpoints. All 48 samples are retained, with no semantic judge or quality pass threshold. The unconditional model has no requested target image or prompt; sources in the grids identify only the conditional prompts.

- `protocol.json`, `manifest.json`: prospective protocol and exact data contract.
- `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log`, `validation-samples.png`: final training evidence.
- `evaluate.py`: matched-protocol guards and fixed evaluation.
- `samples.pt`: float32 array ordered `(model, seed, RGB, height, width)`, shape `(3, 16, 3, 64, 64)`; models unconditional, attention, FiLM.
- `evaluation-metrics.json`: fixed-corruption denoising MSE on all pilot train/validation images.
- `comparison-seeds-*.png`: all sixteen seeds beside both conditional models.
- `verification.json`, `SHA256SUMS`: reproducibility checks and full artifact checksums.

The final validation noise MSE is 0.021055, versus 0.020637 for attention and 0.020333 for FiLM. All sixteen unconditional samples retain poor quality; removing the text task does not resolve the observed generation problem under this budget. No further training is launched.

See the [report](../../docs/unconditional-control-64x64.md) for results and interpretation.

## Complete comparison grids

![Seeds 0–3](comparison-seeds-00-03.png)

![Seeds 4–7](comparison-seeds-04-07.png)

![Seeds 8–11](comparison-seeds-08-11.png)

![Seeds 12–15](comparison-seeds-12-15.png)
