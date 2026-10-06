# Full-split 64×64 checkpoint with 82-position captions

Fresh training with all 7,757 training and 969 validation images; fixed final endpoint 2,000 updates, batch 16, width 64, attention-only full-caption conditioning, 100 diffusion steps, AdamW 2e-4, seed 42 and four CPU threads. The encoder allocates the schema-derived 82 positions. This initial learning curve covers approximately four epochs; it is not a convergence claim.

The [report](../../docs/full-split-schema82-64x64.md) describes the protocol and results. `protocol.json` freezes the source commit, configuration and evaluation hashes. The preceding 79-position checkpoint is not resized or resumed.

From the repository root:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional \
  --manifest checkpoints/conditional-full-64x64-schema82-step2000/manifest.json \
  --vocab checkpoints/conditional-full-64x64-schema82-step2000/vocab.json \
  --steps 2000 --batch-size 16 --base-channels 64 --timesteps 100 \
  --learning-rate .0002 --samples 16 --device cpu --threads 4 \
  --log-every 100 --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-conditional-full-schema82-step2000

PYTHONPATH=. .venv/bin/python checkpoints/conditional-full-64x64-schema82-step2000/evaluate.py
PYTHONPATH=. .venv/bin/python checkpoints/conditional-full-64x64-schema82-step2000/verify.py
```

- `manifest.json`, `vocab.json`, `protocol.json`: original source split, corrected capacity and fixed protocol.
- `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log`, `sample-prompts.json`: training evidence and final resumable state.
- `validation-step-*.png`: all sixteen scheduled samples at each of the five evaluation points.
- `caption-effect.json`, `prompt-edits/`: all-validation caption effect and all 48 fixed edit samples.
- `evaluate.py`, `verify.py`, `verification.json`, logs and `SHA256SUMS`: reproduction and checks.

No test/OOD samples or KID are produced in this step. Pixel response and noise loss are not semantic correctness or distributional-quality scores. Historical checkpoints have different text initialization; comparisons with them are descriptive.

Completed with 31,988 examples (4.12376 epochs), final validation MSE 0.01776087324, and cycled/correct-caption ratio 1.00279144. Mean pixel RMSE is 0.007672 for color edits, 0.004485 for shape edits and 0.245510 for changing seed. Samples remain poor and useful semantic control is unverified. Training/data time is 2,370.65 seconds; process peak RSS is 1,172.88 MiB. All scheduled grids and all 48 edit samples are retained.

Verification passes for source/configuration hashes, full split IDs and fingerprints, epoch/batch accounting, exact replay of all training noise, exact validation/edit-noise reproduction and two regenerated prompt samples. `verification.json` records the scope. Checksums cover all artifact files; no ignored data-run directories are included.
