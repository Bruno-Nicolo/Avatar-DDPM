# Full-data 64×64 continuation to 5,000 updates

Bounded continuation of the archived step-2,000 schema82 checkpoint with identical training configuration, all 7,757 training and 969 validation images, optimizer/RNG state and epoch cursor. The final endpoint is fixed prospectively at 5,000 total updates. See the [report](../../docs/full-split-schema82-continuation-64x64.md).

`protocol.json` freezes hashes of all starting-artifact files, production source and evaluation scripts. No architecture, objective, sampler, LR, caption or split change is introduced.

From the repository root:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional \
  --manifest checkpoints/conditional-full-64x64-schema82-step5000/manifest.json \
  --vocab checkpoints/conditional-full-64x64-schema82-step5000/vocab.json \
  --steps 5000 --batch-size 16 --base-channels 64 --timesteps 100 \
  --learning-rate .0002 --samples 16 --device cpu --threads 4 \
  --log-every 100 --eval-every 500 --checkpoint-every 500 \
  --resume checkpoints/conditional-full-64x64-schema82-step2000/checkpoint.pt \
  --output data/runs/64x64/reproduced-conditional-full-schema82-step5000

PYTHONPATH=. .venv/bin/python checkpoints/conditional-full-64x64-schema82-step5000/evaluate.py
PYTHONPATH=. .venv/bin/python checkpoints/conditional-full-64x64-schema82-step5000/compare.py
PYTHONPATH=. .venv/bin/python checkpoints/conditional-full-64x64-schema82-step5000/verify.py
```

Evaluation reads the archived final checkpoint. All 48 final prompt-edit samples are retained alongside the same prior 48 samples in four comparison sheets. Original/color/shape variants change only the declared attribute; pixel response is not semantic correctness. No test/OOD generation or KID is performed.

- `manifest.json`, `vocab.json`, `protocol.json`: unchanged data/text and fixed continuation protocol.
- `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log`, `sample-prompts.json`: resumable final state and cumulative training evidence.
- `validation-step-*.png`: step-2,000 reference and every newly scheduled sixteen-sample grid.
- `caption-effect.json`, `prompt-edits/`, `comparison.json`, `comparison-pairs-*.png`: every paired validation result.
- `evaluate.py`, `compare.py`, `verify.py`, verification evidence, logs and `SHA256SUMS`: reproduction and checks.

Completed with 79,970 examples (10.30940 epochs), final validation noise MSE 0.01197935429, and cycled/correct-caption ratio 1.18331314. Added training/data time is 3,421.11 seconds; cumulative time is 5,791.76 seconds. Color/shape edit pixel RMSE is 0.024467/0.006971, versus 0.205760 for changing seed. All prior and final edit samples are preserved in four comparison sheets. Image structure and caption sensitivity improve, but satisfactory quality and useful face-shape control are not established.

Verification passes for the unchanged starting archive, configuration/IDs/history prefixes, full epoch/batch accounting, exact replay of every training-noise draw, exact first-resumed-loss reproduction, exact caption/edit-noise reproduction and two regenerated prompt samples. `verification.json` records the scope; checksums cover all archive files.
