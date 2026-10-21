# Training

Each run starts from scratch with a standard PyTorch DataLoader and compact
checkpoints for inference. The CLI exposes eight options. Hashing, saved RNG
states and exact continuation are omitted. Historical results at the end of this
page retain their original protocols and archived sources.

## Arguments

| Argument | Purpose | Default |
| --- | --- | --- |
| `--conditional` | Train the text encoder and cross-attention with the U-Net | Unconditional baseline |
| `--attribute-teacher` | Enable the fixed semantic training recipe with this teacher checkpoint | Disabled |
| `--images` | Limit the number of training images for a smaller run | Full training split |
| `--output` | Select the run's output directory | `data/runs/training` |
| `--steps` | Number of optimizer updates | 1,000 |
| `--batch-size` | Number of images per batch | 32 |
| `--learning-rate` | AdamW learning rate | 0.0002 |
| `--device` | Use `auto`, `cpu`, `mps` or `cuda` | `auto` |

Model width, diffusion steps, seed, paths and monitoring intervals are fixed
project settings at the top of `train.py`, rather than additional CLI switches:

- Raw images: `data/raw/cartoonset10k/`; prepared files: `data/prepared/manifest.json` and `vocab.json`.
- Base width: 32; diffusion steps: 100; initial seed: 42; CPU threads: 4.
- Log every 25 updates; validate, generate samples and save every 250 updates, and at the final update.
- Four fixed-seed sample images per evaluation; use the entire validation split.

Run [data preparation](data.md) first. It generates the vocabulary exclusively
from the train split. The generator and text encoder do not require pretrained
weights. The optional semantic recipe requires its qualified training teacher.

## Data and batches

`AvatarDataset` loads normalized 32×32 images into RAM once. Conditional datasets
also prepare caption IDs and validity masks once. Train and validation remain
separate; ordinary test and compositional OOD do not enter the training loop.

Without a teacher, `DataLoader(shuffle=True)` visits each selected image once per
epoch. The last partial batch is retained, and a new iterator starts the next
epoch until the update budget is reached. `--images` selects the first N sorted
training IDs; it is not the historical stratified selection procedure.

## Training loop and optional supervision

1. Load a batch and encode its captions when using text conditioning.
2. Sample a timestep and Gaussian noise for every image.
3. Mix clean pixels with noise and predict the injected noise.
4. Compute noise MSE, backpropagate and update the weights with AdamW.

When `--attribute-teacher` is supplied with `--conditional`, training always uses
PyTorch's `WeightedRandomSampler` to balance observed shape/hair/beard-presence
cells, and the `practical` caption policy. The frozen teacher adds attribute
Cross Entropy through the estimated clean images. Only requested attributes
receive supervision. The teacher must have been trained on the manifest's train
split and must pass the existing label and head qualification checks.

This is the single semantic recipe retained from the selected demo. Its fixed
weights are face color 0.02, face shape 0.01, hair 0.03, hair color 0.01, facial
hair 0.01 and glasses 0.01; its alpha floor is 0.001. These values are explicit
constants in `train.py` and recorded in the run configuration. The old color-only
teacher path and configurable experimental variants have been removed from the
training code. `training_captions.py` now contains only the practical recipe;
the former partial and covered variants remain in the original archived sources.

A new from-scratch run does not reproduce the selected demo's multi-phase
history or establish its quality and conditioning scores. Inference still uses
the exact requested text, and training never promotes weights to the demo.

## Run

```sh
.venv/bin/python -m avatar_diffusion.train --conditional \
  --images 128 --batch-size 16 --steps 1000 \
  --output data/runs/conditional-example
```

To enable semantic supervision, add:

```sh
--attribute-teacher checkpoints/semantic-probes-full-train/teacher.pt
```

Use a new output directory for each run. Existing checkpoints are protected from
overwriting. Interrupted training must be restarted; Python, NumPy and PyTorch
are seeded initially, without promising identical results across devices or
library versions.

## Validation and outputs

Validation prepares fixed CPU tensors of timesteps and Gaussian noise for the
whole validation split before batching. Each image keeps the same corruption
when changing batch size, and the last partial batch is weighted by image count.
A local generator keeps validation separate from the training random stream.
This vectorized panel differs from the earlier per-image seed schedule; archived
validation results must be reproduced with their original sources.

Validation MSE measures noise prediction, not quality or prompt adherence. Logs
average training loss and MSE by image count, with attribute CE components when
the teacher is enabled. Sample grids retain their independent fixed seeds and
nearest-neighbor enlargement. Memory counters describe the whole process and
backend allocations rather than isolated model memory.

- `config.json`: CLI arguments, model settings, semantic recipe and evaluation seeds.
- `checkpoint.pt`: latest model; `best.pt`: model with the lowest validation MSE.
- `history.json`: training losses, batch sizes, logs and validation measurements.
- `metrics.json`: final losses, example counts, timing and memory measurements.
- `samples/step-NNNNNN.png`: sample grids, including the untrained model.
- `sample-prompts.json`: exact captions and seeds used for conditional grids.

Checkpoints contain weights, configuration, vocabulary and evaluation metadata,
without optimizer or RNG state. `sample_conditional.load_model` loads conditional
checkpoints for generation. The demo keeps its explicitly selected checkpoint.

## Historical measurements

The following commands, resume tests and numerical results describe the archived
implementation. Removed flags are historical records, not current usage.

## Pilot results — 2026-09-26

The original pilot ran 250 unconditional optimizer updates on CPU in the project `.venv`, using PyTorch 2.14.0, four intra-op threads, and the unchanged U-Net. No validation subset was used: every evaluation covered all 969 validation images. Test and compositional-OOD pixels were not read.

| Optimizer step | Fixed validation noise MSE |
| ---: | ---: |
| 0 | 1.188541 |
| 125 | 0.121126 |
| 250 | 0.080419 |

The run processed 7,981 training examples (1.029 epochs), including the 13-image final batch of epoch one at step 243. The last training logging window had MSE `0.092851`. All losses and gradient norms remained finite. These training and validation losses use different corruptions and image sets; their numerical difference is not by itself an estimate of a generalization gap.

Measured costs:

| Measurement | Value |
| --- | ---: |
| Training image loading | 50.53 s |
| Forward/backward/optimizer updates | 86.37 s |
| Total loading + updates | 136.90 s |
| Mean training throughput | 58.30 images/s |
| Three full validation passes | 25.39 s |
| Three 16-image sampling grids | 22.79 s |
| Process peak resident memory | 266.09 MiB |

At the end of the pilot, `data/runs/unconditional-pilot/` contained `run.log`, the histories and metrics, both latest and best checkpoints at step 250, and sample grids at steps 0, 125, and 250. The pilot summary is preserved as `pilot-metrics.json`; the continuation below updated the other state files. Visual inspection shows early face-like structure but substantial noise. The pilot establishes a functioning and numerically stable training pipeline; it does not establish acceptable image quality.

The pilot led to a budget of **5,000 total updates**, about 20.6 epochs, with validation and 16 samples every 500 steps. The initial estimate for continuing from step 250 was **45–55 minutes on this CPU**; the measured continuation was faster, as reported below. This extrapolates the pilot throughput; decoding costs, host load, and thermal behavior can change the elapsed time. It does not extrapolate image quality or convergence. No accelerator speedup is assumed.

```sh
.venv/bin/python -m avatar_diffusion.train \
  --device cpu --steps 5000 --batch-size 32 --samples 16 \
  --eval-every 500 --checkpoint-every 500 --log-every 25 \
  --output data/runs/unconditional-pilot \
  --resume data/runs/unconditional-pilot/checkpoint.pt
```

The test suite at that revision had 15 passing checks, including exact CPU continuation with its epoch-based loader. Dataset and training RNG state were saved in the pilot checkpoint. The continuation command above was executed and has now finished; its target of 5,000 steps has already been reached.


## Completed baseline — 5,000 updates

The format-3 checkpoint was resumed from step 250 without changing architecture, optimizer settings, input splits, or random-state configuration. The run finished all 5,000 updates and processed **159,620 examples**, equivalent to **20.58 epochs**. All 969 validation images were evaluated every 500 steps; ordinary-test and compositional-OOD images remained untouched.

| Update | Fixed validation MSE |
| ---: | ---: |
| 250 | 0.080419 |
| 500 | 0.053257 |
| 1,000 | 0.036344 |
| 1,500 | 0.030634 |
| 2,000 | 0.026566 |
| 2,500 | 0.023965 |
| 3,000 | 0.022315 |
| 3,500 | 0.020715 |
| 4,000 | 0.020022 |
| 4,500 | 0.018970 |
| 5,000 | 0.018402 |

The final checkpoint is also the best by fixed validation MSE: **0.018402**, a **77.1% reduction** from the pilot's step-250 value. Every scheduled validation improved on its predecessor. The last 25-update training window had MSE `0.021564`. Training-window MSE uses fresh random corruptions and can fluctuate even while fixed validation improves.

The continuation spent **1527.8 seconds** on data loading and optimizer updates and **94.0 seconds** on validation and sample generation: about **27.0 minutes** in these measured phases. Across the pilot and continuation, loading/updates took `1664.7` seconds, with a mean throughput of `95.9` images/s. The continuation process's peak RSS was **438.6 MiB**. Startup, checkpoint I/O, and logging overhead are excluded from these phase timings.

The 16 final fixed-seed samples show recognizable avatar heads with different hair, skin colors, and accessories. Background noise is much lower than in the pilot, but faces and small details remain soft or malformed in some samples. This is a usable unconditional comparison checkpoint, not a completed quality evaluation. Neither FID/KID nor held-out test metrics have been measured here, and the fixed 16 seeds do not establish distribution-wide diversity or generalization.

Artifacts in `data/runs/unconditional-pilot/`:

- `checkpoint.pt` and `best.pt`: both verified at step 5,000, with identical finite model tensors. The saved sampler cursor is epoch 20, batch 140; RNG and optimizer state support further continuation.
- `continuation-5000.log`: full output of the resumed run.
- `metrics.json` and `history.json`: final summary and complete training/validation history.
- `samples/step-005000.png`: all 16 final samples, in the same seed order as earlier grids.
- `learning-curve.png` and `learning-curve.svg`: training-window and fixed-validation MSE curves, plotted on a logarithmic scale.

The architecture and training code were unchanged during this continuation. Mutable run artifacts remain under the Git-ignored `data/runs/` directory. A versioned copy of the final checkpoint, configuration, metrics, sample grid, and learning curve is preserved in [checkpoints/unconditional-32x32-step5000](../checkpoints/unconditional-32x32-step5000/README.md), with SHA-256 checksums and loading/resume instructions.
