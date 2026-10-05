# Resolution: 64×64 four-target diagnostic

The 64×64 four-target diagnostic fails the predeclared overfit gate after 8,000 updates: 0/64 accepted requested-target reconstructions, compared with 63/64 at 32×32. The pipeline supports 64×64 correctly, but the current width and training budget do not yield successful reconstruction. Full-split training remains on hold. The assignment in the README permits either resolution.

## Implementation

The manifest selects 32 or 64 pixels. Every preprocessing field is validated before decoding; unknown fields, unsupported resolutions and missing settings are rejected. Both resolutions are supported experiment configurations, with no checkpoint conversion or resolution fallback. Source PNGs are composited on white and resized directly with Lanczos; 32×32 inputs are never enlarged to build the 64×64 dataset.

The model reads the resolution from the dataset and records it in its checkpoint. The U-Net retains three levels: 32/16/8 or 64/32/16. Block names and conditioning metadata describe the actual feature sizes. Sampling coordinates, Gaussian noise, validation corruptions, real evaluation images and reconstruction metrics use the same resolution. The baseline's attention remains at quarter resolution, so its query count increases from 64 to 256; the parameter count remains 413,635 at base width 32. The auxiliary dual-attention CLI choice is now `attention-dual`, which describes both resolutions.

The attribute probe also accepts the manifest resolution. Its classifier input grows with the feature map (1,144,722 parameters at 64×64). A model/probe manifest resolution mismatch is rejected. The probe must be trained and audited at 64×64 before its conditioning metrics can inform the main experiment. Higher real-image accuracy would still not calibrate it on generated images.

## Data and reproduction

```sh
.venv/bin/python -m avatar_diffusion.prepare_data \
  --image-size 64 --output data/prepared/64x64
```

Compared with the existing 32×32 manifest, all record assignments and split definitions are identical. Vocabulary files are byte-identical: 135 tokens, maximum length 79. Counts remain 7,757 training, 969 validation, 971 ordinary test and 303 compositional-OOD. Held-out pairs remain (face_color 0, face_shape 4) and (4, 6).

The reproducible [pipeline check](../checkpoints/resolution-64x64-smoke/README.md) runs unconditional and conditional training for 20 updates on 128 train/16 validation images, loads a trained probe, audits it and executes paired conditioning evaluation. This verifies the execution path; neither the short diffusion training nor the one-epoch probe supports a quality claim. Probe validation accuracy is 18.75% for both attributes.

The four-target diagnostic uses the same first four training IDs as the historical 32×32 overfit checkpoint, without changing the baseline architecture or noise-MSE objective:

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --manifest data/prepared/64x64/manifest.json \
  --vocab data/prepared/64x64/vocab.json \
  --images 4 --validation-images 4 --steps 1000 --batch-size 4 \
  --base-channels 32 --timesteps 100 --samples 2 \
  --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/conditional-overfit

.venv/bin/python -m avatar_diffusion.evaluate_conditional \
  --checkpoint data/runs/64x64/conditional-overfit/checkpoint.pt \
  --count 4 --output data/runs/64x64/conditional-overfit-evaluation
```

## Observations and next gate

At 1,000 updates the fixed four-image validation noise MSE falls from 1.204181 to 0.016660. Training takes 182.79 seconds on CPU with four threads. Process peak RSS is 353.38 MiB. Training and gradient norms remain finite. The run was concurrent with some functional checks, so these timings are not a controlled resolution benchmark.

Reconstruction remains unsuccessful: nearest-target prompt accuracy is 4/16 (25%), with 0/16 samples accepted inside the conservative target-matching radius. The saved grid shows noisy generations with little response to the prompt. Low noise-prediction MSE does not demonstrate good reverse sampling or successful overfit. The historical successful 32×32 diagnostic trained for 8,000 updates; this 1,000-update run is not an equal-budget comparison.

![Source resolution comparison](../checkpoints/resolution-64x64-smoke/source-resolution-comparison.png)

![Four-target generations](../checkpoints/resolution-64x64-smoke/conditional-overfit-evaluation/samples.png)

The protocol fixed before continuation required 8,000 total updates and all four prompts over seeds 0–15. The gate required at least 48/64 accepted requested-target matches and at least 8/16 for each prompt. Failure meant diagnosing the small-set training/sampling behavior before a larger pilot; success would permit a 32×32/64×64 pilot comparison with matching IDs, captions, optimizer, width, seed and update budget. No conditioning-objective optimization was introduced.

Validation: 46 automated tests pass, including 64×64 exact resume, gradients through the text encoder, inference for all three conditioning mechanisms, seeded sampling, original-source resizing and resolution mismatch rejection. No test/OOD pixels or KID experiment were used in this step.

The archived smoke script was executed again in a new directory: model weights, loss histories, probe history/metrics/audit and generated conditioning tensors match exactly. Saved control and dual-attention 32×32 checkpoint inference also reproduces the previously archived first-prompt, seed-zero tensors exactly.


## Continuation to 8,000 updates

The [final 64×64 artifact](../checkpoints/conditional-64x64-step8000/README.md) preserves the checkpoint, complete 64-sample evaluation, fixed gate, continuation command and a direct-corruption diagnostic. Training resumed from the saved 1,000-update state with unchanged data, optimizer, width, schedule and conditioning. It reached 32,000 examples seen; cumulative training/data time is 932.94 seconds and process peak RSS is 429.94 MiB. Final four-image validation noise MSE is 0.003874. These timings include the initial run and are not a controlled hardware benchmark against the historical 32×32 run.

Only the final checkpoint was evaluated against the predeclared reconstruction gate. The best-validation checkpoint and intermediate previews were not substituted.

| Four-target diagnostic, 8,000 updates | 32×32 reference | 64×64 |
| --- | ---: | ---: |
| Nearest-target prompt matches | 64/64 | 39/64 |
| Accepted requested-target reconstructions | 63/64 | 0/64 |
| Accepted matches by prompt | 15, 16, 16, 16 | 0, 0, 0, 0 |
| Correct-caption noise MSE on training targets | 0.004743 | 0.006503 |
| Cycled-caption noise MSE on training targets | 0.051874 | 0.015329 |
| Cycled/correct noise-MSE ratio | 10.937 | 2.357 |

Nearest-target matches at 64×64 are 1/16, 9/16, 14/16 and 15/16 by prompt. Nevertheless, every sample lies outside the conservative matching ball of its nearest target. The final generations retain substantial noise, color errors and variation between seeds. All 64 samples are saved; the four consecutive seed pages make them inspectable without choosing the most attractive examples. Distances and matching radii are computed separately at each resolution; this is an overfit diagnostic, not a perceptual quality comparison.

**Gate failed.** Full-split 64×64 training remains on hold. More input pixels did not produce successful four-pair reconstruction with the current capacity and update budget.

## Direct-corruption diagnostic

The diagnostic script evaluates the same four known training targets at timesteps 0, 9, 29, 49, 69, 89 and 99. At each resolution, one CPU noise tensor with seed 10042 is reused across timesteps. The tensors have different dimensions and are not paired pixelwise between resolutions. Correct captions are used. The script reconstructs clipped x0 with the same algebra used by the sampler and records noise MSE, full-image RMSE and foreground RMSE in RGB [0,1].

At low noise the 64×64 reconstructions retain the targets well. At intermediate noise, errors are larger than at 32×32:

| Timestep | Foreground reconstruction RMSE, 32×32 | Foreground reconstruction RMSE, 64×64 |
| --- | ---: | ---: |
| 9 | 0.0247 | 0.0310 |
| 29 | 0.0437 | 0.0673 |
| 49 | 0.0889 | 0.1632 |
| 69 | 0.2303 | 0.3382 |

Both models produce poor single-step x0 estimates at very high noise; that observation alone cannot explain the 64×64 failure, since the 32×32 reverse chain succeeds. The intermediate-noise deficit and lower caption-loss ratio indicate weaker learned denoising/conditioning at 64×64 in this diagnostic. They do not identify a unique cause, establish a sampler bug or prove that increasing capacity will solve it.

The next controlled experiment should test U-Net capacity on these same four targets at 64×64, before full-split training: change base channels from 32 to 64 while retaining the data, text mechanism, objective, seed, update budget and reconstruction gate. The current step adds no loss weighting, guidance or sampler modification. A capacity experiment would train a new model from scratch and use this failed final checkpoint as its control.

![Final checkpoint, seeds 0–3](../checkpoints/conditional-64x64-step8000/overfit-seeds-00-03.png)

![Known-target denoising at 64×64](../checkpoints/conditional-64x64-step8000/teacher-forced-64.png)


Artifact verification: the final checkpoint retains the initial 1,000 loss-history entries and identical configuration, reaches 32,000 examples and sampler epoch 8,000, and matches the archived manifest/vocabulary. Every reconstruction decision was recalculated from the saved 64 tensors; seed-zero inference matches its saved tensor exactly. The direct-corruption JSON and both sheets reproduce byte-identically, and all 24 artifact checksums pass.


The subsequent [width-64 capacity experiment](resolution-capacity-64x64.md) was completed at the same 8,000-update budget. Accepted reconstructions improved to 25/64, but the fixed gate still failed; the completed bounded continuation to 12,000 updates reduced accepted reconstructions to 16/64. Both final checkpoints fail the fixed gate; full-split training remains on hold.


The subsequently authorized [128-image exploratory pilot](resolution-128-pilot-64x64.md) and its continuation to 4,000 updates are complete. They show lower validation denoising error and a small caption-sensitivity signal, but poor samples and no verified semantic control. The original four-target gate remains failed.
