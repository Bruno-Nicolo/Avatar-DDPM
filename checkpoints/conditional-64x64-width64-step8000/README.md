# Width-64 U-Net at 64×64: four-target diagnostic

Increasing base channels from 32 to 64 improves accepted requested-target reconstructions from **0/64 to 25/64** at 8,000 updates. Nearest-target accuracy rises from 39/64 to 60/64. The predeclared gate still fails: it requires 48/64 accepted matches and at least 8/16 for each prompt; the intervention achieves 5/16, 10/16, 5/16 and 5/16.

This is a four-pair memorization diagnostic, not a full-split conditional model or evidence of compositional generalization. No test/OOD pixels, attribute probe or quality metric were used.

The model was trained from scratch. The sole differing configuration field from the fixed 64×64 control is `base_channels`. Source IDs, captions, vocabulary, optimizer, seed, noise schedule, batch sizes, final update count and sampler cursor match. The independent training-noise generator reaches exactly the same state as the control. Equal seeds do not give equal initialization across differently sized networks.

- `checkpoint.pt`: final model, optimizer, sampler, RNG and training history.
- `config.json`, `history.json`, `metrics.json`, `training.log`: configuration and training evidence.
- `manifest.json`, `vocab.json`: exact preprocessing, split and full-training vocabulary.
- `protocol.json`: predeclared gate, final step and control hashes.
- `overfit-metrics.json`, `overfit-gate.json`, `overfit-samples.pt`, `overfit-samples.png`: every final prompt/seed result.
- `comparison-seeds-*.png`: all 16 seeds in consecutive groups of four, each shown beside the corresponding width-32 sample.
- `evaluate.py`, `compare.py`: reproduce the fixed evaluation and comparison sheets.
- `SHA256SUMS`: complete artifact checksums.

From the repository root, after preparing the source data at 64×64:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --manifest data/prepared/64x64/manifest.json \
  --vocab data/prepared/64x64/vocab.json \
  --images 4 --validation-images 4 --steps 8000 --batch-size 4 \
  --base-channels 64 --timesteps 100 --samples 2 \
  --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-width64

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-width64-step8000/evaluate.py \
  --output data/runs/64x64/reproduced-width64-evaluation

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-width64-step8000/compare.py
```

Evaluation uses the archived final checkpoint. Comparison regenerates the sheets in this artifact directory from both archived sample tensors. The failed control remains unchanged.

The intervention has 1,286,915 parameters, versus 413,635 for the control. CPU training/data time is 1,920.15 seconds; process peak RSS is 563.67 MiB. Final validation noise MSE is 0.004672, despite visibly better reconstructions of the known targets. All results and limitations are discussed in the [capacity experiment report](../../docs/resolution-capacity-64x64.md).

![Seeds 0–3](comparison-seeds-00-03.png)
![Seeds 4–7](comparison-seeds-04-07.png)
![Seeds 8–11](comparison-seeds-08-11.png)
![Seeds 12–15](comparison-seeds-12-15.png)
