# 128-image pilot at 64×64: continuation to 4,000 updates

Final validation noise MSE falls from **0.026825 to 0.020637** (about 23%). Cycled/correct-caption validation MSE rises from 0.9988 to **1.0292**, indicating a small conditioning signal. Images remain blurred and largely dominated by the seed; acceptable image quality and semantic control are not demonstrated.

Bounded continuation of the archived 2,000-update model on the same 128 training and 32 validation images. The endpoint is fixed at 4,000 total updates (16,000 examples; 125 epochs). Model width, vocabulary, full captions, objective, optimizer, seed, noise schedule and sampler remain unchanged. No test/OOD pixels are used.

`protocol.json` records the starting checkpoint and evaluation hashes before training. Evaluation checks identical configuration, source IDs and the first 2,000 history entries, then replays the added training-noise draws to verify the final generator state. Only the final checkpoint is evaluated; no intermediate checkpoint or seed is selected based on the result.

From the repository root:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional \
  --manifest checkpoints/conditional-64x64-128-pilot-step4000/manifest.json \
  --vocab checkpoints/conditional-64x64-128-pilot-step4000/vocab.json \
  --steps 4000 --batch-size 4 --base-channels 64 --timesteps 100 \
  --samples 2 --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --resume checkpoints/conditional-64x64-128-pilot-step2000/checkpoint.pt \
  --output data/runs/64x64/reproduced-128-pilot-step4000

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-128-pilot-step4000/evaluate.py
PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-128-pilot-step4000/compare.py
```

Evaluation uses the archived final checkpoint. It measures fixed-corruption caption effects on all training and validation images and reproduces the exact original 16 prompts and seeds 0–1. The prior pixel prompt-sensitivity diagnostic is now declared before evaluation. Pixel distances and noise MSE are not semantic attribute accuracy or image-quality scores.

- `manifest.json`, `vocab.json`, `selection.json`, `protocol.json`: unchanged selection and fixed continuation protocol.
- `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `continuation.log`, `sample-prompts.json`, `validation-samples.png`: complete final training evidence.
- `pilot-metrics.json`, `pilot-samples.pt`, `train-samples-*.png`, `validation-samples-*.png`: every final prompt/seed result.
- `comparison-*.png`: every fixed sample beside its 2,000-update counterpart.
- `evaluate.py`, `compare.py`: reproduce evaluation and comparison grids.
- `SHA256SUMS`: complete artifact checksums.

Results and limitations are recorded in the [pilot report](../../docs/resolution-128-pilot-64x64.md). The starting artifact remains unchanged.

Training/data time is 999.87 seconds cumulatively, including 539.38 seconds for this continuation. Process peak RSS is 585.22 MiB; parameter count is unchanged at 1,286,915. All evaluation metrics and 32 tensors reproduce exactly, all four comparison grids reproduce byte-identically, and artifact checksums pass.

![Training prompts 0–3](comparison-train-00-03.png)
![Training prompts 4–7](comparison-train-04-07.png)
![Validation prompts 0–3](comparison-validation-00-03.png)
![Validation prompts 4–7](comparison-validation-04-07.png)
