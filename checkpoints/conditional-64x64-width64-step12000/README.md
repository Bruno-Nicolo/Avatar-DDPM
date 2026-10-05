# Width-64 at 64×64: bounded continuation to 12,000 updates

Continuing the fixed four-target model from 8,000 to 12,000 updates reduces accepted requested-target reconstructions from **25/64 to 16/64**. Counts by prompt change from 5, 10, 5, 5 to **2, 2, 1, 11**. Nearest-target accuracy changes from 60/64 to 58/64. The unchanged gate requires 48/64 accepted matches and at least 8/16 per prompt; it fails.

This diagnostic measures memorization of four training pairs. It provides no full-split quality or compositional-generalization evidence. All four prompts and seeds 0–15 were evaluated at the final predeclared endpoint. No checkpoint or sample selection was applied after observing the result. The experiment stops at 12,000 updates.

The starting checkpoint and evaluation hashes are fixed in `protocol.json`. Configuration, training/validation IDs, captions and the original history are unchanged. Replaying the 4,000 additional training-noise draws reaches the exact final generator state. The sampler reaches epoch 12,000 with 48,000 examples.

- `checkpoint.pt`: final model, optimizer, RNG, sampler and complete training history.
- `config.json`, `history.json`, `metrics.json`, `continuation.log`: configuration and training evidence.
- `manifest.json`, `vocab.json`: exact preprocessing, split and full-training vocabulary.
- `protocol.json`: predeclared endpoint, unchanged gate and initial-state hashes.
- `overfit-metrics.json`, `overfit-gate.json`, `overfit-samples.pt`, `overfit-samples.png`: all final prompt/seed results.
- `comparison-seeds-*.png`: every seed beside its 8,000-update result, in consecutive groups of four.
- `evaluate.py`, `compare.py`: reproduce the fixed evaluation and complete comparison sheets.
- `SHA256SUMS`: complete artifact checksums.

From the repository root, with the source data prepared at 64×64:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --manifest data/prepared/64x64/manifest.json \
  --vocab data/prepared/64x64/vocab.json \
  --images 4 --validation-images 4 --steps 12000 --batch-size 4 \
  --base-channels 64 --timesteps 100 --samples 2 \
  --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --resume checkpoints/conditional-64x64-width64-step8000/checkpoint.pt \
  --output data/runs/64x64/reproduced-width64-step12000

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-width64-step12000/evaluate.py \
  --output data/runs/64x64/reproduced-width64-step12000-evaluation

PYTHONPATH=. .venv/bin/python checkpoints/conditional-64x64-width64-step12000/compare.py
```

Evaluation uses this archived final checkpoint. Comparison uses both archived sample tensors. The 8,000-update artifact remains unchanged.

Training/data time is 2,876.16 seconds cumulatively, including 956.01 seconds for this continuation. Process peak RSS is 578.39 MiB; the model still has 1,286,915 parameters. Correct-caption known-target noise MSE decreases to 0.002117 and the cycled/correct ratio rises to 13.083, despite worse final reconstruction. Final four-image validation noise MSE is 0.004419. These measurements do not identify the cause of the discrepancy. See the [capacity report](../../docs/resolution-capacity-64x64.md) for interpretation and the next proposed diagnostic.

Verification recalculates all 64 matching decisions, reproduces seed-zero inference tensor-exactly and regenerates all four comparison sheets byte-identically. Manifest, vocabulary, sampler and examples are checked against the checkpoint; all artifact checksums pass.

![Seeds 0–3](comparison-seeds-00-03.png)
![Seeds 4–7](comparison-seeds-04-07.png)
![Seeds 8–11](comparison-seeds-08-11.png)
![Seeds 12–15](comparison-seeds-12-15.png)
