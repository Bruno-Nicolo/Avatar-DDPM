# 128-image pilot at 64×64

Exploratory training on 128 source-training images and 32 source-validation images, at 64×64 with base width 64. The subset covers all 75 seen color/shape pairs with one or two examples each. The main-training vocabulary and held-out split assignments are preserved. No test/OOD pixels are used.

The final checkpoint has validation noise MSE **0.026825**, versus 0.075670 and 0.082022 for the four-target controls on these same 32 validation images. Caption cycling has virtually no effect (ratio **0.9988**), and the complete grids remain blurred and largely insensitive to the prompt. This is not a successful conditional model.

The model trains from scratch for a fixed 2,000 updates, batch size four, seed 42, full captions and the unchanged 100-step noise schedule. This is an initial pilot, not an equal-budget causal dataset-size comparison or a demonstration of full-split quality. No automatic extension is permitted by the recorded protocol.

From the repository root:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional \
  --manifest checkpoints/conditional-64x64-128-pilot-step2000/manifest.json \
  --vocab checkpoints/conditional-64x64-128-pilot-step2000/vocab.json \
  --steps 2000 --batch-size 4 --base-channels 64 --timesteps 100 \
  --samples 2 --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-128-pilot

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-128-pilot-step2000/diagnose.py
PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-128-pilot-step2000/evaluate.py
```

The evaluation uses the archived final checkpoint. It regenerates every fixed seed for eight sorted training and eight sorted validation prompts. Diagnostics compare the frozen four-target control checkpoints, with hashes checked against `protocol.json`.

- `manifest.json`, `vocab.json`, `selection.json`, `protocol.json`: data and predeclared endpoint/evaluation.
- `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log`, `validation-samples.png`: final training state and evidence.
- `denoising-diagnostic.json`, `teacher-forced-step*.png`, `diagnose.py`: fixed-corruption comparison of the previous regression.
- `diagnostic-reproduction.json`: byte-reproduction hashes for the diagnostic JSON and grids.
- `pilot-metrics.json`, `pilot-samples.pt`, `train-samples-*.png`, `validation-samples-*.png`, `evaluate.py`: complete fixed pilot evaluation.
- `SHA256SUMS`: artifact checksums.

See the [pilot report](../../docs/resolution-128-pilot-64x64.md) for results, interpretation and limitations.

Training/data time: 460.48 seconds; process peak RSS: 480.91 MiB; 8,000 examples seen. The post-hoc pixel prompt-sensitivity diagnostic is labeled explicitly in `pilot-metrics.json`. No semantic attribute accuracy is claimed.
