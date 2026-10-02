# Text-conditioned DDPM

## Architecture and assignment scope

The conditional model trains every weight from scratch: the existing 32×32 pixel-space U-Net, a two-layer Transformer text encoder, and cross-attention. It uses no pretrained encoder, diffusion model, VAE, or Diffusers pipeline.

The encoder uses learned word and positional embeddings, hidden size 64, four attention heads, a 256-wide feed-forward layer, GELU, and zero dropout. Padding is masked in self-attention and cross-attention. Two independently initialized Transformer layers preserve token-level representations. The U-Net's 8×8 features query these tokens through four-head cross-attention with a residual connection. Sampling encodes each prompt once and reuses it for all 100 reverse steps.

The U-Net uses base width 32 in both the four-image experiment and the completed full-split CPU baseline. The assignment recommends 64–128; the smaller width keeps the CPU training budget manageable. Its weak full-split prompt control and the subsequent conditioning pilots are documented separately. The noise schedule, objective, image preprocessing, and reverse process match the unconditional baseline.

The experiment uses Cartoon Set 10k, which the assignment permits, and the saved compositional split holding out face-color/face-shape pairs (0, 4) and (4, 6). The saved training-only vocabulary supplies token IDs and maximum length. Captions are read from the selected train/validation CSVs. No test or OOD images or captions are loaded by the trainer. Checkpoints embed the vocabulary and hash selected source images and metadata; changes invalidate resume. The shared trainer preserves optimizer, RNG, and epoch cursor for exact CPU continuation in the same environment.

## Four-image experiment

Run from the repository root:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --images 4 --validation-images 4 --batch-size 4 \
  --steps 8000 --device cpu --threads 4 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 250 --samples 4 \
  --output data/runs/conditional-overfit

.venv/bin/python -m avatar_diffusion.evaluate_conditional \
  --checkpoint data/runs/conditional-overfit/checkpoint.pt \
  --output data/runs/conditional-coverage --count 16
```

`train` is the shared training entry point; `--conditional` enables the encoder and cross-attention. Omit the image limits for full-split training. Periodic grids use validation captions listed in `sample-prompts.json`; they are separate from the training-target reconstruction check.

The reconstruction check uses the four training captions and the same 16 seeds for each prompt, including identical reverse-process noise across prompts. It reports a requested-target confusion matrix, nearest-target accuracy, and acceptance within half the closest target-to-target foreground distance. The latter matches the unconditional tiny-set diagnostic. It also compares noise MSE with correct and cyclically shuffled captions on identical corruptions, and reports mean pairwise RGB RMSE across seeds for each prompt. Pixel distances are measured in [0,1]; they are not perceptual metrics.

The contact sheet places the requested target at the start of each row and seed-ordered generations to its right. All seeds are included. Memorization of four complete captions does not establish control of individual attributes or compositional generalization.

## Measured result (2026-09-27)

The CPU run used seed 42, four training images, batch size 4, 100 diffusion steps, AdamW at 2e-4, and four CPU threads. It trained to step 4,000 and resumed to step 8,000 with the same configuration. All model weights were initialized from scratch.

| Diagnostic | Step 4,000 | Step 8,000 |
| --- | ---: | ---: |
| Requested target is nearest, 64 samples | 54/64 | 64/64 |
| Requested target passes foreground matching radius | 30/64 | 63/64 |
| Noise MSE with correct captions | 0.009821 | 0.004743 |
| Noise MSE with cyclically shuffled captions | 0.037045 | 0.051874 |

At step 8,000, each prompt's 16 samples has its own target as nearest neighbor. Accepted matches per prompt are 15, 16, 16, and 16. Shuffling captions increases the fixed-corruption MSE about 10.9-fold. Visual inspection confirms reconstruction of all four avatars, with residual variation and some background tint. This supports the four-pair memorization check; it does not measure unseen attribute combinations.

The correct/shuffled loss probe uses one seeded noise tensor (seed 10042) at timesteps 10, 30, 50, 70, and 90. Mean pairwise pixel RMSE across 16 seeds is 0.0471, 0.0407, 0.0418, and 0.0402 for the four prompts. Low diversity is expected for one training target per complete caption.

The model has **413,635 parameters**. Cumulative data loading and optimizer updates took **320.17 seconds**. Generating the 64 final samples took **15.51 seconds**, or **0.242 seconds/image**, including text encoding. Peak process RSS was 333.23 MiB in the initial training process, 331.20 MiB in the resumed process, and 291.73 MiB during evaluation. These are CPU measurements on this machine, not GPU estimates.

Validation MSE on only four separate validation images changed from 1.195332 to 0.006737. This tiny noise-prediction probe is not a generalization or image-quality benchmark, and it is not used as the success criterion for overfitting.

The [versioned step-8,000 snapshot](../checkpoints/conditional-32x32-step8000/README.md) preserves the checkpoint, configuration, metrics, and sample grids. The mutable run artifacts remain ignored by Git:

- `data/runs/conditional-overfit/checkpoint.pt`: complete step-8,000 model, optimizer, vocabulary, RNG, and sampler state.
- `data/runs/conditional-coverage/metrics.json`: all 64 requested-target decisions and captions.
- `data/runs/conditional-coverage/samples.png`: all prompts and seeds, with target images in the first column.
- `data/runs/conditional-coverage/metrics-step4000.json`: earlier diagnostic for comparison.

Checkpoint SHA256: `c153804635b2e3d8b474a220468806381765b61a3d586731e797e12992ff1048`.

## Prompt inference

```sh
.venv/bin/python -m avatar_diffusion.sample_conditional \
  --checkpoint data/runs/conditional-overfit/checkpoint.pt \
  --prompt 'a cartoon avatar with blue eyes.' --seed 42 \
  --output data/runs/prompt.png
```

The command saves a native 32×32 PNG. For this tiny experiment, use an exact training caption from the evaluation JSON to reproduce a learned target. Free-form or partial descriptions are outside the structured training distribution; unknown words map to `<unk>` and overlong prompts fail explicitly.

## Current assignment status

| Requirement | Current implementation |
| --- | --- |
| Pixel-space DDPM implemented in PyTorch | Shared forward noising, noise prediction, and ancestral reverse loop |
| Tokenizer fitted on training text only | Existing saved vocabulary; no vocabulary fitting in training or evaluation |
| Text encoder trained from scratch | Two Transformer layers, width 64, four heads |
| U-Net and conditioning trained from scratch | Three spatial resolutions and token cross-attention at 8×8 |
| Unconditional baseline | Versioned 5,000-step checkpoint, retained unchanged |
| Prompt and seed demonstration | `demo` uses the saved full-split conditional checkpoint and writes a 32×32 PNG; prompt control remains weak |
| Ordinary and compositional evaluation | Completed for the 5,000-step full-split baseline; weak text control and unreliable OOD shape judgments are documented in [conditioning evaluation](conditioning-evaluation.md) |
| Quality, conditioning, diversity, runtime metrics | KID, eight-seed diversity, conditioning diagnostics, parameter counts, sampling time, and memory are reported in [quality evaluation](quality-evaluation.md) and [conditioning evaluation](conditioning-evaluation.md) |
| Report and oral presentation | Implementation notes exist; final report and slides remain pending |

## Completed full-split evaluation and remaining deliverables

The [saved full-split conditional model](../checkpoints/conditional-full-32x32-step5000/README.md) trained on all 7,757 training images for 5,000 updates. Its ordinary/OOD conditioning evaluation finds weak text control. The [quality evaluation](quality-evaluation.md) compares it with the unconditional baseline using KID and measures same-prompt diversity across eight seeds. These results do not establish compositional generalization.

The subsequent validation-only [hair-balanced pilot](conditioning-hair-balanced-pilot.md) also failed its shape-control gate. Another full-split run with the pilot architecture is on hold; the existing attention-only baseline remains the model used for evaluation and the [prompt-and-seed demo](../README.md#demo).

The remaining deliverables are the consolidated final report and oral presentation, including the negative conditioning result, evaluation limitations, and recommendations for improvement.

## Verification

The test suite checks that padding cannot affect valid token representations, gradients reach the text encoder and cross-attention, changing text affects fixed-seed samples, and conditional training resumes exactly. The unconditional continuation tests remain active.

The [ordinary and compositional conditioning evaluation](conditioning-evaluation.md) of the 5,000-step full-split model finds weak control despite a slightly lower validation noise MSE than the unconditional baseline.
