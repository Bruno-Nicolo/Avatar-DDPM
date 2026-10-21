> Delivery note: development tests and experimental Python runners were removed.
> References to them below describe the development environment; recover the
> matching sources and hashes from the archives or the pre-cleanup revision
> `90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`.
> Current report reproduction commands are in [the report guide](../report/README.md).

# Full-split unconditional training

New training uses GELU. Results recorded before the course-style refactor describe the SiLU reference. Use `--reference` when sampling or evaluating original checkpoints. Frozen historical runs require the pre-refactor revision; see [course model notes](course-model.md).

The model remains the 283,075-parameter, 32×32 U-Net described in [unconditional.md](unconditional.md). This stage scales the data pipeline and monitoring, without adding text conditioning or changing the architecture.

## Data and epoch order

`AvatarDataset` reads the saved manifest and decodes one image at a time through the existing white-composite, Lanczos-resize, `[-1, 1]` transform. It does not cache the full image dataset in CPU or accelerator memory. Train and validation are separate datasets. The trainer never opens ordinary-test or compositional-OOD images.

By default all 7,757 training and 969 validation images are used. `--images` and `--validation-images` optionally restrict the respective sorted ID lists for small experiments. There is no augmentation at this stage.

A PyTorch `DataLoader` uses an epoch batch sampler with a permutation generated from `seed + epoch`. Every image is visited once per epoch. The final partial batch is retained: with batch size 32, an epoch has 243 updates, the last containing 13 images. The sampler cursor advances only after a successful optimizer update. The loader uses zero worker processes to keep memory accounting and exact continuation straightforward; image decoding happens in the training process.

At startup the trainer hashes the selected source files, filenames, and manifest to detect changed input contents on resume. Hashing reads source bytes but does not decode or retain all images. The checkpoints record the selected IDs and hashes.

## Reproducible validation and samples

Validation uses one fixed Gaussian corruption and diffusion timestep per validation image. Each sorted validation index has its own CPU generator seeded by `training_seed + 10000 + index`. The loss is averaged over all RGB pixels, including the correctly weighted last batch. Validation does not advance the training generator or update model parameters. Its image set, seed and method are recorded in `config.json`.

At step zero, every `--eval-every` updates, and the final step, the trainer:

1. Evaluates the complete selected validation split.
2. Generates `--samples` images using the same independent seed list each time (default seeds 20042–20057).
3. Saves the grid to `samples/step-NNNNNN.png`, with eight columns in seed order.
4. Saves the latest checkpoint and saves `best.pt` when validation improves.

The best checkpoint is selected by validation MSE, not by visual selection of samples. MSE measures noise prediction; it is not FID/KID or a measure of prompt control.

## Run and resume

```sh
.venv/bin/python -m pip install -r requirements.lock.txt
.venv/bin/python -m avatar_diffusion.train \
  --device cpu --steps 250 --batch-size 32 \
  --eval-every 125 --checkpoint-every 125 --log-every 25 \
  --samples 16 --output data/runs/unconditional-pilot
```

This is the pilot command. The default command uses the whole training split, 1,000 updates, a batch size of 32, and evaluation/checkpoint intervals of 250. It automatically selects CUDA, MPS, or CPU in that order; only CPU has been verified here. Deterministic algorithms are required; unsupported backend operations raise errors.

To continue a format-3 run, keep the model, data, seed, optimizer, batch size, device, thread settings, and sample count unchanged and set the desired total number of updates:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --device cpu --steps 6000 --batch-size 32 --samples 16 \
  --eval-every 250 --checkpoint-every 250 --log-every 25 \
  --output data/runs/unconditional-pilot \
  --resume data/runs/unconditional-pilot/checkpoint.pt
```

Output/logging/checkpoint/evaluation intervals and target step count may change. A fresh run refuses to overwrite an existing checkpoint. The most recent checkpoint is replaced atomically. Keep the same output directory when resuming to retain prior grids and the best checkpoint.

Format 3 saves the model, optimizer, epoch and consumed-batch cursor, loss history, validation history, cumulative data/update time, and all RNG states, including the separate corruption generator. Earlier formats have no epoch cursor and are inference-only; no sampler state is invented for them. Inference and the historical overfit coverage evaluator still use their saved model weights.

The automated exact-continuation test compares six uninterrupted updates against three followed by three resumed updates, crossing epoch boundaries and resuming mid-epoch. Parameters, optimizer state, sampler cursor, loss sequence, RNG state, final validation loss, and sample PNG bytes match exactly on CPU in the recorded environment. Additional tests verify full epoch coverage, partial-batch handling, and deterministic validation without training-RNG changes.

## Outputs and measurements

- `config.json`: arguments, execution environment, optimizer, split contents/hashes, validation and sample seeds.
- `checkpoint.pt`: latest restart state; `best.pt`: best validation checkpoint seen in this output directory.
- `history.json`: per-update training MSE and batch sizes, logging-window statistics, and all validation measurements. MSE in each logging window is weighted by the number of images.
- `metrics.json`: final summary including validation losses, images processed, effective epochs and throughput.
- `samples/step-NNNNNN.png`: fixed-seed grids, including the untrained model.

Logging-window statistics include data-loading seconds, update seconds, images/second, and the maximum gradient norm. Losses and gradient norms must remain finite; gradients are not clipped. Data and update time exclude validation and image generation, whose times are reported separately. Logging, checkpoint I/O, source hashing, and Python startup are not included in the training throughput estimate.

`process_peak_rss_mib` is the operating system's process-lifetime peak resident memory, including PyTorch, image decoding and evaluation; it is not isolated model memory. CUDA reports its allocated-memory peak; MPS reports current allocation at measurement times. Neither accelerator was used for the CPU pilot.

Run the checks with:

The development suite was run before delivery cleanup. Its recorded final
result is retained in `report/evidence/final-evaluation/code-tests.log`.

## Pilot results — 2026-09-26

The command above ran on CPU in the project `.venv`, using PyTorch 2.14.0, four intra-op threads, and the unchanged U-Net. No validation subset was used: every evaluation covered all 969 validation images. Test and compositional-OOD pixels were not read.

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

The test suite now has 15 passing checks, including exact CPU continuation with the new epoch-based loader. Dataset and training RNG state were saved in the pilot checkpoint. The continuation command above was executed and has now finished; its target of 5,000 steps has already been reached.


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
