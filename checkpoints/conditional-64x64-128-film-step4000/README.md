# Matched width-64 FiLM intervention at 4,000 updates

Train the existing multiscale FiLM model from scratch on the identical 128 training and 32 validation images at 64×64. Retain full captions, vocabulary, seed, optimizer, noise schedule, batch size and fixed 4,000-update budget. Compare only the final checkpoint with the archived attention-only control.

Common initial weights and outputs are tensor-identical; FiLM projections start at zero. Parameter count is 1,328,515 versus 1,286,915 (+3.2%). Configurations, selected source IDs, update budget, batch sizes, final sampler and training-noise generator state are checked before evaluation. No test/OOD pixels or semantic judge are used.

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --conditioning multiscale-film \
  --manifest checkpoints/conditional-64x64-128-film-step4000/manifest.json \
  --vocab checkpoints/conditional-64x64-128-film-step4000/vocab.json \
  --steps 4000 --batch-size 4 --base-channels 64 --timesteps 100 \
  --samples 2 --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-128-film

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-128-film-step4000/evaluate.py
```

Evaluation uses the archived final checkpoint and regenerates all fixed samples and comparison grids in this artifact directory. The source control artifacts remain unchanged.

- `protocol.json`, `manifest.json`, `vocab.json`: prospective intervention protocol and exact data contract.
- `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log`, `sample-prompts.json`, `validation-samples.png`: final training evidence.
- `pilot-metrics.json`, `pilot-samples.pt`: full-split-within-pilot caption effects and every fixed original train/validation sample.
- `edits/`: all 48 original/color/shape tensors, exact selection, per-pair and fixed-noise metrics, grids and references.
- `comparison-*.png`: every fixed control/intervention comparison.
- `evaluate.py`: matched-protocol verification and paired evaluation.
- `SHA256SUMS`: complete artifact checksums.

The final run slightly improves validation MSE (0.020333 versus 0.020637), but all paired grids retain poor image quality and weak attribute response. FiLM is not promoted. `verification.json` records the protocol, tensor and grid checks.

See the [report](../../docs/conditioning-film-64x64.md) for final measurements, interpretation and limits. Pixel distances and caption-loss effects do not establish semantic accuracy.

## Complete paired grids

![comparison-train-00-03](comparison-train-00-03.png)

![comparison-train-04-07](comparison-train-04-07.png)

![comparison-validation-00-03](comparison-validation-00-03.png)

![comparison-validation-04-07](comparison-validation-04-07.png)

![comparison-edits-seed0-00-03](comparison-edits-seed0-00-03.png)

![comparison-edits-seed0-04-07](comparison-edits-seed0-04-07.png)

![comparison-edits-seed1-00-03](comparison-edits-seed1-00-03.png)

![comparison-edits-seed1-04-07](comparison-edits-seed1-04-07.png)
