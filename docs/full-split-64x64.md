# Initial full-split conditional experiment at 64×64

This experiment returns to the main learning task: generation from full avatar captions on a representative training split. Tiny-subset overfit checks remain engineering diagnostics; their custom reconstruction thresholds are not a necessary scientific criterion for training on the full dataset. Passing them would not establish generalization, and failing them does not establish that full-data training cannot work.

## Declared first endpoint

Train from scratch on all 7,757 training images and validate on all 969 validation images. Preserve the original split assignments, the two withheld color/shape combinations, all eighteen caption attributes and the training-only vocabulary. Resize the original PNGs directly to 64×64 with white alpha compositing and Lanczos. The assignment allows both 32×32 and 64×64; this run investigates the higher resolution rather than repairing a resolution violation.

Use the existing attention-only conditional model with width 64, 100 scaled-linear diffusion steps, AdamW at 2e-4, batch size 16, seed 42 and four CPU threads. Stop at exactly 1,000 updates. Keep partial epoch batches. Validate and save sixteen fixed-seed samples at initialization, step 500 and step 1,000. The final checkpoint is the sole endpoint for the declared evaluation, irrespective of its validation ranking or visual quality.

This first stage processes about two epochs. It establishes a measured starting point for subsequent training; it cannot establish convergence or the model's achievable quality. The earlier 32×32 full-data model and 64×64 subset pilots used different widths, batch sizes and training exposure. Their results provide context, not a controlled estimate of a resolution or dataset-size effect.

## Fixed evaluation

- Correct versus whole-split cycled-caption noise MSE on all 969 validation images, using the existing fixed per-image corruption protocol. This measures caption sensitivity during denoising, not semantic correctness.
- Original/color-edited/shape-edited prompts for the first eight sorted validation IDs at both seeds 0 and 1. Retain all 48 images, pixel distances and paired grids. Other caption attributes remain fixed. Pixel response alone does not demonstrate that the requested edit occurred.
- KID on 256 ordinary-test samples and 256 compositional-OOD samples, with the established Inception feature extractor, selection seed 42, generation seeds starting at 100000, fifty subsets of one hundred. Show the first sixteen declared pairs per split. The subset standard deviation is not a confidence interval. Comparing KID against different real distributions does not measure composition accuracy.

Test/OOD evaluation follows training and does not select the endpoint. This evaluation reuses the established source-ID selection policy, so some IDs have already appeared in historical evaluations; it is not a newly blinded benchmark. No uncalibrated 64×64 attribute judge supplies accuracy claims. The declared sample counts must be reported with the metrics.

The [artifact](../checkpoints/conditional-full-64x64-step1000/README.md) stores the protocol, manifest, vocabulary, checkpoint, training evidence and evaluation script. Generated/real KID PNGs are reproducible under the ignored run directory; the artifact retains their selections, KID results and example sheets. No integrity check of reused KID PNGs is added.

## Training and caption results

The fixed endpoint completed all 1,000 updates with 1,286,915 parameters. It processed 15,994 examples, equivalent to 2.06188 epochs; both epoch-end partial batches contain thirteen images. Training/data time was 991.26 seconds (16.52 minutes), full validation passes took 74.80 seconds altogether, and the three sixteen-image sampling grids took 66.26 seconds. Process peak RSS was 1,171.66 MiB; this is the process high-water mark, not isolated model memory.

| Update | Full-validation noise MSE |
| --- | ---: |
| 0 | 1.039903 |
| 500 | 0.032550 |
| 1,000 | 0.022026 |

Final whole-validation MSE is 0.02202635245 with correct captions and 0.02204015665 with cycled captions, a ratio of 1.0006267 (a 0.0627% increase). This point estimate shows very weak sensitivity under the declared corruption protocol. It is not an attribute-accuracy estimate or a significance test.

| Mean RGB pixel RMSE, all sixteen prompt/seed pairs | Value |
| --- | ---: |
| Isolated color edit | 0.005462 |
| Isolated shape edit | 0.004917 |
| Seed change, same original prompt | 0.268661 |

On the eight fixed validation targets, color-edited/correct noise MSE is 0.999739 and shape-edited/correct MSE is 0.999905. These edits do not increase noise error on this small selection. All four paired sheets were inspected, retaining all 48 samples: outputs for a given seed are very similar across source captions and edits. Samples have noisy backgrounds, fragmentary dark/color masses, displaced features and little coherent face structure. Useful semantic control and satisfactory image quality are not demonstrated at this endpoint.

![All original/color/shape variants, prompts 0–3, seed 0](../checkpoints/conditional-full-64x64-step1000/prompt-edits/pairs-seed0-00-03.png)

This early endpoint does not identify the cause of poor generation. It also does not establish that data size, resolution or architecture caused a regression relative to historical runs. More complete epochs are needed before judging this architecture. The prompt-length limitation discovered below should be addressed before investing in a longer new run; it cannot be fixed by increasing the training budget of the current checkpoint. Subsequent evaluations on the same test IDs must be described as exploratory, since the current results have already been inspected.

## Evaluation interruption and prompt coverage

The initial ordinary-test evaluation stopped after 128 logged samples when a full caption required 80 tokens. The saved vocabulary/learned positional table supports at most 79. This is a pipeline input-coverage failure, independent of image quality. The training-only observed maximum does not guarantee coverage of unseen valid combinations.

A metadata-only audit over every test/OOD caption finds one unsupported ordinary-test ID out of 971, and no unsupported OOD IDs out of 303. Coverage is therefore 970/971 (99.897%) for ordinary prompts and 303/303 (100%) for OOD prompts under these exact structured captions. No caption was truncated and no checkpoint parameter was changed.

The original protocol, evaluation script and failed log are preserved. An explicit post-failure amendment excludes that one ID from both sides of the ordinary KID selection, keeps count 256 and the existing seeded selection policy, and uses a fresh run directory. The OOD policy is unchanged. Ordinary KID consequently describes supported-caption inputs, not all-prompt system performance. This exclusion is based on tokenizer compatibility, not output appearance; it remains a post hoc amendment and must be disclosed.

The artifact retains the unsupported ID and complete caption in `unsupported-prompts.json`, the amendment, and both evaluation scripts. The original partial KID PNGs remain in the ignored failed-run directory; they are not reused for the amended measurement.

The maximum possible full-caption length computed from the fixed attribute-label schema is 82 tokens including BOS/EOS. The next implementation step should give new text encoders capacity for this schema-derived bound while keeping token frequencies/mappings training-only. Changing the learned positional table affects model initialization and requires a fresh run; adding rows to the existing checkpoint would introduce untrained parameters. This issue does not invalidate the completed noise-loss and supported-prompt measurements.

## Held-out distribution results

| Supported full-caption evaluation | Generated/real images | KID mean | Subset standard deviation |
| --- | ---: | ---: | ---: |
| Ordinary test | 256 / 256 | 0.470935 | 0.007374 |
| Compositional OOD, 128 per withheld pair | 256 / 256 | 0.474351 | 0.006561 |

The Inception weights hash matches the historical 32×32 evaluation exactly. The ordinary supported pool excludes one of the original 971 source IDs. The first sixteen declared source/generated pairs from each split were inspected: generated images remain noisy, fragmented and weakly related to their captions. These values are consistent with poor distributional quality at the initial endpoint. Similar ordinary/OOD KID values do not demonstrate correct composition; the real reference distributions differ and no reliable generated-image semantic score is available.

Preparing all 256 OOD source/generated PNG pairs took 377.25 seconds, about 1.47 seconds per pair including source reads, caption encoding, sampling and PNG writes. This is not an isolated inference latency measurement. Inception extraction/KID calculation took 81.12 seconds for ordinary and 93.83 seconds for OOD. The ordinary preparation time reported in its final JSON is only 0.005 seconds because its PNGs had already been generated before a cache-path failure. It must not be interpreted as generation speed.

The first KID attempt used PyTorch's default cache outside the writable project directory and failed after image generation. Calculation then reused the completed ordinary PNGs with the already available Inception weights under `TORCH_HOME=data/runs/torch-cache`. This operational interruption did not change model, selections, features or metric configuration. Both failure logs are retained; no integrity audit of reused KID PNGs was performed.

The current checkpoint is an inspectable initial baseline, not an improved final model. The immediate code correction is the schema-derived text capacity of 82 tokens for newly trained full-caption models. A subsequent full-data run with a larger declared epoch budget is needed to assess quality beyond this two-epoch checkpoint. Neither that correction nor further training is claimed complete in this report.

## Verification

All training/validation IDs and source fingerprints match the checkpoint. Epoch batch sizes include both thirteen-image partial batches; 15,994 examples and sampler epoch 2 / next batch 30 are verified. Replaying all 1,000 timestep/noise draws reaches the exact saved training-generator state. Whole-validation caption metrics and the edit-noise metrics reproduce exactly; two original-prompt samples reproduce tensor-for-tensor. All 48 edit tensors have the declared shape, finite values and normalized range. Test/OOD selections, distinct source counts and split membership are verified. Original and amended evaluation scripts match their recorded hashes. No production source file was changed; the existing core-test baseline is not a newly rerun test result. Artifact checksums are generated and verified, excluding ignored KID PNGs.

## Subsequent text-capacity correction — 2026-10-06

The [schema-capacity correction](text.md) is complete for new vocabularies and models: 82 full-caption positions, identical training-only token IDs, identical source split manifests, and all 10,000 real captions successfully encoded. All 54 tests pass, including longest-caption model gradients and exact training continuation. The archived 1,000-step checkpoint and its original capacity/evaluation remain unchanged. No fresh full-data training has been run as part of this correction.
