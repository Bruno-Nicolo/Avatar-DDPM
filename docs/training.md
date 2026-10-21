# Training

The current trainer starts from scratch on each run. It uses a normal PyTorch
`DataLoader`, an initial random seed and compact checkpoints for inference.
Hashing, saved RNG states and exact training continuation have been removed to
keep the implementation focused on diffusion. The historical results below use
the original trainer and remain unchanged; reproduce them from their archived
sources, as described in [the report guide](../report/README.md).

## Data and batches

`AvatarDataset` reads the manifest and loads 32×32 RGB images in `[-1, 1]`.
Conditional training also returns token IDs and their validity masks. Train and
validation are separate; neither ordinary test nor compositional OOD is used
for training. Images are decoded and normalized once when each dataset is
created, then always kept in RAM. Captions and token IDs are also prepared once.
There is no cache option to enable or disable.

The default `DataLoader(shuffle=True)` visits each selected training image once
per epoch and keeps the last partial batch. The loop starts a new iterator when
an epoch ends and stops after `--steps` optimizer updates. An optional
`--balance-conditioning-sampling` uses PyTorch's `WeightedRandomSampler` with
replacement to balance observed semantic cells; this changes how often images
are drawn, rather than changing the dataset.

`--images` and `--validation-images` restrict the sorted image lists for small
runs. `--training-selection` accepts explicit training IDs instead of `--images`.

## Training loop

1. Load a batch and encode its captions when using text conditioning.
2. Sample a diffusion timestep and Gaussian noise for each image.
3. Mix the clean images with noise and predict that noise with the U-Net.
4. Compute the noise MSE, backpropagate and update weights with AdamW.

Optional color or semantic teachers add attribute Cross Entropy through the
estimated clean image. They remain frozen, and semantic teachers must use the
manifest's training split. Partial-caption policies supervise only attributes
mentioned in the generated training caption. These additions do not change
inference text or promote new weights to the demo.

## Run

```sh
.venv/bin/python -m avatar_diffusion.train --conditional \
  --images 32 --validation-images 8 --batch-size 8 --steps 100 \
  --device cpu --eval-every 50 --checkpoint-every 50 --log-every 25 \
  --samples 4 --output data/runs/conditional-example
```

Omit `--conditional` for the unconditional baseline. Use a new output directory
for each run; the trainer refuses to overwrite an existing `checkpoint.pt`.
There is no `--resume` or parent-initialization option. Interrupted training must
be restarted. Python, NumPy and PyTorch are seeded before model construction;
identical results across different devices or library versions are not promised.

## Validation and outputs

Validation uses a fixed corruption and timestep per validation image, so losses
at different training steps can be compared. The final partial batch is weighted
by its actual pixel count. Fixed-seed sample grids show how generation changes.
Validation MSE measures noise prediction, not image quality or prompt adherence.

- `config.json`: training arguments, model dimensions and evaluation seeds.
- `checkpoint.pt`: latest model; `best.pt`: model with the lowest validation MSE.
- `history.json`: training losses, batch sizes, logs and validation measurements.
- `metrics.json`: final losses, examples processed, timing and memory measurements.
- `samples/step-NNNNNN.png`: generated grids, including the untrained model.
- `sample-prompts.json`: exact captions and seeds used for conditional sample grids.

Checkpoints save the model state, configuration and vocabulary, update and example
counts, and train/validation image names used by the evaluators. The optimizer,
RNG states and histories are not embedded in the checkpoint. Histories remain
separate JSON files. `sample_conditional.load_model` reconstructs the conditional
model for generation; the demo continues to use its explicitly selected weights.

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
