# Initial full-split conditional checkpoint at 64×64

Train from scratch on 7,757 training images, with all 969 validation images. This first endpoint is fixed at 1,000 updates with batch size 16, width 64, attention-only full-caption conditioning, 100 diffusion steps, AdamW 2e-4 and seed 42 on CPU. It represents about two epochs and is not a convergence claim. See the [report](../../docs/full-split-64x64.md) for results and limits.

The prospective `protocol.json` fixes the endpoint, configuration and evaluation. The original split assignments and training-only vocabulary are preserved. Test/OOD images do not participate in optimization or checkpoint selection. The earlier single-image reconstruction threshold does not gate this run.

From the repository root:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --manifest checkpoints/conditional-full-64x64-step1000/manifest.json \
  --vocab checkpoints/conditional-full-64x64-step1000/vocab.json \
  --steps 1000 --batch-size 16 --base-channels 64 --timesteps 100 \
  --learning-rate .0002 --samples 16 --device cpu --threads 4 \
  --log-every 100 --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/reproduced-conditional-full-step1000

TORCH_HOME=data/runs/torch-cache PYTHONPATH=. .venv/bin/python checkpoints/conditional-full-64x64-step1000/evaluate.py
PYTHONPATH=. .venv/bin/python checkpoints/conditional-full-64x64-step1000/verify.py
```

The evaluation script reads the archived final checkpoint. It saves whole-validation caption-effect metrics, all 48 fixed validation prompt-edit tensors and grids, and KID with matched selections of 256 ordinary-test and 256 OOD images. The sixteen example pairs per split are the first declared records, without visual selection. KID PNGs live under `data/runs/64x64/conditional-full-step1000-supported-captions-evaluation/`; rerunning in that directory uses the existing evaluator's reuse behavior. Remove that ignored evaluation directory before running if fresh generation is wanted. No integrity check of reused KID PNGs is performed.

- `manifest.json`, `vocab.json`, `protocol.json`: data and declared experiment.
- `checkpoint.pt`, `config.json`, `history.json`, `metrics.json`, `training.log`, `sample-prompts.json`, `validation-step*.png`: training evidence and all scheduled sample grids.
- `caption-effect.json`, `prompt-edits/`: denoising sensitivity and all isolated-edit samples.
- `test-kid.json`, `compositional_ood-kid.json`, `*-selection.json`, `*-examples.png`: distribution metrics, records and complete declared example sheets.
- `evaluate.py`, `verify.py`, `verification.json`, `SHA256SUMS`: reproduction and checks.

KID is not prompt accuracy; pixel differences are not semantic correctness. No uncalibrated attribute judge supplies accuracy scores. Subset standard deviation is not a confidence interval. Different widths and training exposure prevent attributing comparisons with historical 32×32 checkpoints to resolution alone.

The original evaluation failed on one 80-token test caption, beyond the saved limit of 79. Coverage is 970/971 ordinary and 303/303 OOD captions. `evaluate-initial.py`, `evaluation-initial-failed.log`, `unsupported-prompts.json` and `evaluation-amendment.json` disclose this failure and the amended measurement. Ordinary KID uses the supported-caption pool only. Training and checkpoint contents are unchanged.

Completed: 15,994 examples (2.06188 epochs), final validation noise MSE 0.022026, cycled/correct-caption ratio 1.000627, ordinary/OOD KID 0.470935/0.474351. Samples remain poor and semantic control is unverified. Training/data time is 991.26 seconds; peak process RSS is 1,171.66 MiB. The cache-path failure and resume are retained in `evaluation-cache-failed.log` and `evaluation.log`; ordinary PNG generation predates the reported near-zero preparation time in its KID JSON.

Verification passes for source fingerprints, full split IDs, batch/sampler accounting, exact replay of all training-noise draws, exact validation/edit-noise reproduction, and two exact regenerated prompt samples. `verification.json` records the scope. Artifact checksums exclude ignored run directories and reused KID PNGs.
