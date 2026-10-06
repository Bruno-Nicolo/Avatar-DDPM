# Full-data 64×64 continuation from 2,000 to 5,000 updates

Resume the [82-position full-caption checkpoint](full-split-schema82-64x64.md) exactly, adding 3,000 updates without resetting its weights, AdamW state, epoch cursor or random generators. The prospective endpoint is 5,000 total updates, approximately ten epochs. The [artifact](../checkpoints/conditional-full-64x64-schema82-step5000/README.md) records hashes of every starting-artifact file before continuation.

## Fixed configuration and evaluation

Retain all 7,757 training and 969 validation IDs, source split, vocabulary, full eighteen-attribute captions, width 64, attention-only conditioning, 100 diffusion steps, AdamW 2e-4, batch 16, seed 42 and four CPU threads. No architecture, noise objective, sampler or learning-rate intervention is introduced. Partial epoch batches remain in the sequence.

Validate on all 969 fixed corruptions and save sixteen fixed-seed samples at new steps 2,500, 3,000, 3,500, 4,000, 4,500 and 5,000. Retain the previous step-2,000 grid for context. Evaluate only the declared final checkpoint, even if an intermediate grid or validation value looks better.

At the endpoint, measure correct versus whole-split cycled-caption MSE on the complete validation split. Reuse the original first eight sorted validation prompts, seeds zero and one, and original/color/shape variants, with all other attributes fixed. Retain all 48 final tensors and all previous/new paired sheets. Pixel distances and caption-loss sensitivity are diagnostic, not semantic accuracy. No uncalibrated judge supplies color/shape correctness scores.

No new test/OOD generations or KID are produced in this continuation; validation is the development split. This is one trained initialization, and ten epochs do not by themselves establish convergence, generalization or correct composition. The comparison follows the same model trajectory rather than claiming an isolated architecture or resolution benefit.

Verification checks source/configuration hashes, unchanged starting archive, identical prior history prefixes, all source IDs and fingerprints, batch/example counts and epoch cursor. Replay the complete training corruption sequence to its final state, and independently reproduce the first loss after resuming the step-2,000 checkpoint. Reproduce validation metrics, edit-noise metrics and two fixed prompt samples before sealing artifact checksums.

## Completed endpoint and costs

All 5,000 updates completed with 1,287,107 parameters, 79,970 examples and 10.30940 epochs. The continuation adds 47,982 examples (6.18564 epochs) to the original 31,988. Ten epoch-end batches contain thirteen images; the other consumed batches contain sixteen.

| Measured CPU cost | Initial 2,000 updates | Additional 3,000 | Cumulative 5,000 |
| --- | ---: | ---: | ---: |
| Training/data seconds | 2370.65 | 3421.11 | 5791.76 |
| Full-validation seconds | 141.38 | 169.84 | 311.21 |
| Scheduled-grid seconds | 156.46 | 155.92 | 312.38 |

Added training/data time is 57.02 minutes; cumulative training/data time is 96.53 minutes. These figures exclude validation, generation, checkpoint I/O and startup hashing. Peak RSS in the continuation process is 1,147.55 MiB; the original process peak was 1,172.88 MiB. The different process high-water marks do not demonstrate a memory improvement in the unchanged model.

## Learning curve

| Update | Fixed full-validation noise MSE |
| --- | ---: |
| 2,000 | 0.017761 |
| 2,500 | 0.015440 |
| 3,000 | 0.015754 |
| 3,500 | 0.014003 |
| 4,000 | 0.012402 |
| 4,500 | 0.012458 |
| 5,000 | 0.011979 |

Final MSE is 32.6% lower than at step 2,000. The step-3,000 and step-4,500 values regress slightly relative to the immediately preceding scheduled evaluation. These fluctuations are retained; the final checkpoint is also the lowest scheduled validation MSE, but its endpoint was fixed before training. There is one initialization and no significance estimate.

All six newly scheduled sample grids and the original step-2,000 grid were inspected. Final samples have more defined eyes, face-like structure and hair than at step 2,000. Several heads remain deformed or incomplete, with blurred boundaries and repeated seed-dependent features. Intermediate grids also show substantial global tonal changes. More training improves the observed endpoint but does not establish satisfactory image quality or convergence.

![All sixteen fixed seeds at step 2,000](../checkpoints/conditional-full-64x64-schema82-step5000/validation-step-002000.png)

![All sixteen fixed seeds at step 5,000](../checkpoints/conditional-full-64x64-schema82-step5000/validation-step-005000.png)

## Conditioning and complete paired comparison

| Same fixed validation protocol | Step 2,000 | Step 5,000 |
| --- | ---: | ---: |
| Correct-caption noise MSE, all 969 images | 0.017761 | 0.011979 |
| Cycled-caption noise MSE, all 969 images | 0.017810 | 0.014175 |
| Cycled/correct ratio | 1.002791 | 1.183313 |
| Mean color-edit RGB pixel RMSE | 0.007672 | 0.024467 |
| Mean shape-edit RGB pixel RMSE | 0.004485 | 0.006971 |
| Mean seed-change RGB pixel RMSE | 0.245510 | 0.205760 |

Cycling whole captions now raises MSE by 18.33%, compared with 0.279% at step 2,000. This is substantially greater caption sensitivity on the declared fixed corruptions, not a semantic accuracy or significance estimate. Cycling changes every described attribute at once, so it does not isolate which attributes the model uses.

All 48 original/color/shape tensors per checkpoint, the same eight source IDs and both seeds are retained in four side-by-side sheets. Selection/source hashes and caption variants match exactly. Color-edit pixel response increases about 3.19× and shape-edit response about 1.55×; both remain much smaller than changing seed. These increases do not establish that requested attributes are rendered correctly. On the eight fixed target/noise cases, color-edited/correct MSE is 1.002375 and shape-edited/correct MSE is 1.000823, still small effects.

Across original full captions, hair tones now vary visibly in some cases, including brown, red/orange and gray. Within each isolated face-color/shape triplet, geometry changes remain subtle and similar seed-dependent facial features recur. Useful face-shape control is not demonstrated; correct face-color edits are not established by a calibrated score. No semantic accuracy, KID or OOD-generalization score is claimed for this checkpoint.

![Every variant, prompts 0–3, seed 0, both checkpoints](../checkpoints/conditional-full-64x64-schema82-step5000/comparison-pairs-seed0-00-03.png)

![Every variant, prompts 4–7, seed 0, both checkpoints](../checkpoints/conditional-full-64x64-schema82-step5000/comparison-pairs-seed0-04-07.png)

![Every variant, prompts 0–3, seed 1, both checkpoints](../checkpoints/conditional-full-64x64-schema82-step5000/comparison-pairs-seed1-00-03.png)

![Every variant, prompts 4–7, seed 1, both checkpoints](../checkpoints/conditional-full-64x64-schema82-step5000/comparison-pairs-seed1-04-07.png)

## Next evaluation

The declared continuation is complete. The next step should measure this fixed checkpoint's ordinary-test and compositional-OOD distributional quality with the established KID protocol, retain all declared examples and report both supported-input coverage and the limits of semantic assessment. The 82-position schema supports all structured captions, so the previous ordinary-test input exclusion is unnecessary. Historical test IDs have already been inspected and any new comparison must remain explicitly exploratory. This evaluation is now [complete](quality-schema82-64x64.md): ordinary/OOD KID are 0.2138/0.2198, with all declared examples and sixteen-prompt/eight-seed diversity retained. The report documents the descriptive historical comparison and limited semantic control.

## Verification

The starting archive and production/evaluation source hashes remain unchanged. Configuration, train/validation IDs and all four original history prefixes (losses, batch sizes, logs, validations) match the step-2,000 checkpoint. Complete batch accounting verifies ten thirteen-image partial batches, 79,970 examples and sampler epoch 10 / next batch 150. Replaying all 5,000 timestep/noise draws reaches the exact saved corruption-generator state. An independent load of the starting model/cursor/generator reproduces the first resumed loss exactly. Whole-validation caption metrics and eight-target edit-noise metrics reproduce exactly; two fixed original-prompt samples reproduce tensor-for-tensor. All 48 final edit tensors are finite, normalized and have the declared shape. Scheduled validation steps and identical prior/final prompt/source/seed selections are verified. Artifact checksums are generated and checked. Production source is unchanged; the existing 54-test baseline was not rerun for this artifact-only continuation.
