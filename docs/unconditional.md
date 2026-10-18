# Unconditional DDPM and small-set overfit check

New training uses GELU. Results recorded before the course-style refactor describe the SiLU reference. Use `--reference` when sampling or evaluating original checkpoints. Frozen historical runs require the pre-refactor revision; see [course model notes](course-model.md).

The first model stage predicts Gaussian noise from a noisy 32×32 RGB avatar and its diffusion timestep. It does not read captions or attributes. The U-Net uses residual blocks with learned sinusoidal time embeddings at 32×32, 16×16, and 8×8 resolution. Two fixed x/y coordinate maps tell the convolutional network where pixels are located. Images enter in `[-1, 1]`; the output has three unconstrained noise channels. The model and the reverse loop are implemented in `avatar_diffusion/ddpm.py` with PyTorch layers.

The forward process is `x_t = sqrt(alpha_bar_t) x_0 + sqrt(1 - alpha_bar_t) epsilon`, where `epsilon` is standard Gaussian noise. A linear schedule scales its endpoints by `1000 / timesteps`: at the default 100 steps, beta runs from `0.001` to `0.2` and the final distribution is near pure noise. Training minimizes mean squared error between `epsilon` and the U-Net prediction at a uniformly sampled timestep. Sampling starts from Gaussian noise and applies the DDPM posterior mean and variance at every step, without skipping steps. Each step clips its predicted clean image to `[-1, 1]` before forming the posterior mean.

## Current training entry point

The trainer now supports the full training split and fixed validation, using a lazy Dataset/DataLoader and checkpoint format 3. See [full-split training](training.md) for the current commands, measurements, and resume procedure. To run a small experiment, pass `--images 4`; new runs use shuffled epochs and an independent validation set. Historical overfit results below used the earlier tiny-set trainer and its fixed training probe.

## Observed overfit run

In the original implementation, on CPU with seed 42, four training images, and 100 diffusion steps, 4,000 optimizer steps took 120 seconds. The U-Net has 283,075 parameters. The fixed-probe MSE fell from `1.1829` to `0.0539` (a `0.0456` final/initial ratio), so the quantitative overfit check passed. The four samples in `data/runs/unconditional-overfit-four-final/comparison.png` visibly resemble training avatars. They mostly repeat two of the four targets; this run demonstrates memorization but does not establish that all four modes are covered. A separate one-image run also passed the probe (`1.1788` to `0.0644`) and produced recognizable copies of its target with color artifacts.

The original runs used another Python 3.13 environment with PyTorch 2.11.0, NumPy 2.4.4, and Pillow 12.2.0. The project `.venv` is now installed and verified with PyTorch 2.14.0, NumPy 2.5.3, and Pillow 12.3.0. The checks below were run in that project environment on CPU. Run artifacts under `data/runs/` are kept locally and ignored by Git.

The unconditional model is the baseline for the later caption-conditioned model. This check does not measure generalization, caption control, or image quality on held-out data.


## 64-seed coverage verification (2026-09-26)

```sh
.venv/bin/python -m avatar_diffusion.evaluate_overfit \
  --checkpoint data/runs/unconditional-overfit-four-final/checkpoint.pt \
  --seed 0 --count 64 --output data/runs/overfit-coverage
```

The evaluator generates each sample independently with its own CPU generator, using seeds 0 through 63. The checkpoint is unchanged (SHA-256 `7cac313f896afb9f389a23e5fd34e9c40760b2546836d5181b9444ebe1df4193`). `coverage.png` shows all samples in seed order and all four reference images; `coverage.json` contains the distances, assignments, seeds, and runtime. `samples.pt` preserves the generated float tensors.

Comparisons use RGB values in `[0, 1]`. The foreground mask is the union of target pixels with any channel below `0.98` (429 pixels). RMSE is computed over those pixels and three channels, so the shared white background cannot dominate the comparison. Every sample has a nearest target, but a match is accepted only if its RMSE is strictly less than half the distance from that target to its closest other target. These disjoint radii provide a conservative aligned-pixel diagnostic; they are not perceptual quality thresholds and do not assess background quality.

| Target | Image | Nearest-target assignments | Accepted matches |
| --- | --- | ---: | ---: |
| 0 | `cs10000053986926948907.png` | 3 | 2 |
| 1 | `cs10000354665834323549.png` | 23 | 16 |
| 2 | `cs10000417372154603123.png` | 14 | 7 |
| 3 | `cs10000524080030775394.png` | 24 | 21 |

All four targets are represented under this criterion: 46/64 samples are accepted, 18/64 are too far from their nearest reference. Target 0 appears infrequently. Visual inspection of the full sheet confirms recognizable examples of every target, along with blurred or mixed examples. Thus the four-image preview was insufficient evidence of missing modes; the larger sample demonstrates coverage but an unbalanced distribution. This is not a generalization or dataset-scale quality evaluation.

## Environment and continuation

`requirements.txt` pins the direct dependencies and `requirements.lock.txt` records the complete tested environment (Python 3.13.5 on macOS arm64). Install with `.venv/bin/python -m pip install -r requirements.lock.txt`.

The earlier format-2 trainer passed a real-data 20-step versus 7+13-step continuation check; its report remains in `data/runs/resume-verification/verification.json`. The current epoch-based trainer requires format 3, including the sampler cursor, and its tests cover continuation across and within epochs. See [training.md](training.md) for the current procedure. Old checkpoints remain available for inference and the coverage analysis; they are not migrated into the new training order.
