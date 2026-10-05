# Four-target 64×64 diagnostic at step 8,000

The predeclared overfit gate failed: **0/64 accepted requested-target reconstructions**, with 0/16 for every prompt. Nearest-target accuracy is 39/64; this does not meet the foreground-distance acceptance criterion. The same four source IDs and captions at 32×32 produced 63/64 accepted matches. This snapshot is a failed diagnostic, not a model for the demo or evidence of better image quality.

The model has 413,635 parameters and uses three feature resolutions (64/32/16), quarter-resolution text cross-attention, the two-layer scratch Transformer, 100 diffusion steps and the noise-MSE objective. Training resumed exactly from the archived 1,000-update checkpoint and reached 8,000 total updates, batch size 4, seed 42. All components were trained from scratch. No test/OOD pixels or attribute probe were used.

Files:

- `checkpoint.pt`: final format-3 model, optimizer, sampler, RNG and training history.
- `config.json`, `history.json`, `metrics.json`, `continuation.log`: launch arguments and training evidence. Cumulative training time includes the earlier 1,000 updates.
- `manifest.json`, `vocab.json`: exact 64×64 preprocessing, split and training-only vocabulary.
- `protocol.json`: fixed final step, seeds, acceptance thresholds and reference hashes.
- `overfit-metrics.json`, `overfit-gate.json`, `overfit-samples.pt`, `overfit-samples.png`: all 64 final generations and per-sample results.
- `overfit-seeds-*.png`: all seeds in four consecutive pages, with no sample selection.
- `denoising-diagnostic.json`, `teacher-forced-32.png`, `teacher-forced-64.png`: direct reconstruction from fixed corruptions of the four known targets at seven timesteps.
- `SHA256SUMS`: checksums for the complete artifact.

From the repository root:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --manifest data/prepared/64x64/manifest.json \
  --vocab data/prepared/64x64/vocab.json \
  --images 4 --validation-images 4 --steps 8000 --batch-size 4 \
  --base-channels 32 --timesteps 100 --samples 2 \
  --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --resume checkpoints/resolution-64x64-smoke/conditional-overfit/checkpoint.pt \
  --output data/runs/64x64/reproduced-continuation

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-step8000/evaluate.py \
  --output data/runs/64x64/reproduced-step8000-evaluation

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-step8000/diagnose.py
```

The continuation command needs the prepared data and the same recorded environment. The evaluation command reads this archived final checkpoint and creates a new evaluation directory. The diagnostic command deterministically regenerates its JSON and two sheets in this artifact directory.

Final validation noise MSE is 0.003874. Correct-caption training-target noise MSE is 0.006503, versus 0.015329 with cyclically shuffled captions (ratio 2.357). These loss values do not demonstrate successful sampling. The direct-corruption diagnostic identifies weaker reconstruction at intermediate noise levels at 64×64; it does not establish a schedule bug or a unique cause. See the [experiment analysis](../../docs/resolution-64x64.md).

All evaluated seeds, in fixed order:

![Seeds 0–3](overfit-seeds-00-03.png)
![Seeds 4–7](overfit-seeds-04-07.png)
![Seeds 8–11](overfit-seeds-08-11.png)
![Seeds 12–15](overfit-seeds-12-15.png)
