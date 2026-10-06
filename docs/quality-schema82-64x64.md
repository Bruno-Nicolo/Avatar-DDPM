# Ordinary-test and compositional-OOD evaluation of the 64×64 schema82 checkpoint

Evaluate the fixed [5,000-update checkpoint](full-split-schema82-continuation-64x64.md), with no further training or checkpoint selection. It has 1,287,107 parameters and has seen 79,970 examples (10.31 epochs). Its validation caption sensitivity is stronger than at 2,000 updates, but isolated face-shape control remains weak.

## Declared protocol

Use the exact ordinary-test and OOD source IDs and generation seeds from the [historical 32×32 quality evaluation](quality-evaluation.md). Preserve its exclusions of the 64 source IDs used in early prompt checks; those comprise 32 ordinary and 32 OOD IDs. No tokenizer-compatibility exclusion is added. The new 82-position checkpoint encodes all 971 ordinary-test and 303 OOD structured captions without unknown tokens; this coverage check does not measure semantic correctness.

For each split, generate 256 images, with generation seeds 100000–100255. Ordinary-test selection uses seed 42; OOD has 128 sources from each withheld color/shape pair, (0,4) and (4,6). Match each generated image to a real image processed directly from its original PNG to 64×64 using the saved transform. Calculate KID with torch-fidelity's Inception-compatible extractor, the same pretrained weights as before, fifty subsets of one hundred, and RNG seed 42. Pretrained weights are used only for evaluation.

The selections and generation seeds are identical to the 32×32 evaluation, but resolution, width, parameter count, batch size and epoch exposure differ. The real reference images are processed to a different resolution. This is a descriptive system comparison, not an isolated estimate of a resolution benefit. These source IDs have already been observed in historical evaluations, so this is explicitly exploratory rather than newly blinded. KID measures distributional similarity, not correct conditioning or composition. Subset standard deviation is not a confidence interval.

Use a fresh ignored run directory for this endpoint. Reproduction retains the existing evaluator's PNG reuse behavior; no integrity check of reused KID PNGs is introduced. The [artifact](../checkpoints/conditional-quality-64x64-schema82-step5000/README.md) retains protocol, matched selections, metric JSONs and the first sixteen declared real/generated pairs per split, without visual selection. Full KID PNGs remain under the reproducible ignored run directory.

Measure same-prompt diversity on the first sixteen declared ordinary-test prompts, each at seeds zero through seven: 128 additional generations. Preserve every image in the complete grid and in four four-prompt sheets. Report within-prompt mean and minimum pairwise RGB pixel RMSE. Pixel diversity is not semantic diversity or prompt accuracy. No uncalibrated 64×64 attribute judge supplies semantic scores.

For OOD visuals, the selection groups all 128 sources of the first withheld pair before all 128 of the second. Before receiving the OOD score, add a sheet for declared indices 128–143, alongside the original indices 0–15. This displays sixteen examples per pair without selecting by appearance. `example-policy-amendment.json` records the addition; checkpoint, KID selections, metric settings and diversity protocol are unchanged.

## Completed KID measurements

| Conditional checkpoint | Ordinary KID | Ordinary subset std | OOD KID | OOD subset std |
| --- | ---: | ---: | ---: | ---: |
| Historical 32×32, 5,000 updates | 0.171673 | 0.011551 | 0.178051 | 0.009841 |
| Schema82 64×64, 5,000 updates | 0.213814 | 0.010716 | 0.219826 | 0.010972 |

Each score uses 256 generated and 256 real images. IDs, seeds, extractor weights and metric settings match exactly. The observed 64×64 KID values are higher under this protocol; these results do not demonstrate that the current larger model improves distributional quality over the historical 32×32 checkpoint. No significance claim or confidence interval is supplied from overlapping subset standard deviations.

| Training context | 32×32 | 64×64 |
| --- | ---: | ---: |
| Parameters | 413,635 | 1,287,107 |
| Batch size | 32 | 16 |
| Examples processed | 159,620 | 79,970 |
| Effective epochs | 20.58 | 10.31 |

Both models were trained from scratch for 5,000 optimizer updates, but their exposure, capacity and reference preprocessing differ. The 32×32 comparison is descriptive and does not isolate whether resolution, training budget or architecture caused the higher KID. The earlier 64×64 one-thousand-update model had KID about 0.47; it also had a different positional table/initialization and source selections, so that comparison is context rather than a controlled duration effect.

## Complete declared visual examples

All sixteen ordinary pairs and sixteen pairs from each withheld combination were inspected. Faces and hair are recognizable in many samples, but generated heads remain distorted, with unclear edges, displaced facial features and mismatched colors/accessories. Some deep-brown source captions in the first OOD group produce much lighter generated faces. The second group also has shape/color discrepancies. These observations from declared examples do not establish an accuracy rate over either whole split.

Ordinary and OOD KID differ by about 0.0060. Their real reference distributions differ, and distribution scores do not test whether the generated face has the requested shape/color pair. A similar KID is therefore not evidence of correct compositional generalization. The prior validation prompt-edit evaluation remains the separate evidence for weak isolated face-shape control; no calibrated semantic score is available for these generated test images.

![First sixteen declared ordinary pairs](../checkpoints/conditional-quality-64x64-schema82-step5000/test-examples.png)

![First sixteen declared OOD pairs, color0/shape4](../checkpoints/conditional-quality-64x64-schema82-step5000/compositional_ood-examples.png)

![First sixteen declared OOD pairs, color4/shape6](../checkpoints/conditional-quality-64x64-schema82-step5000/compositional_ood-second-pair-examples.png)

## Evaluation costs

All 512 KID samples were newly generated for this evaluation. Ordinary pair preparation took 417.95 seconds and Inception/KID computation took 106.98 seconds. OOD pair preparation took 422.25 seconds and features/KID took 121.11 seconds. Preparation includes source reads, caption encoding, sampling and PNG writes; its approximately 1.63/1.65 seconds per pair is not an isolated inference-latency benchmark. Weights were loaded from the existing project cache. Generation timing depends on host load and is not a controlled speed comparison with the historical run.

## Same-prompt diversity and inspection

All 128 declared generations were inspected across the four sheets below. Mean within-prompt pairwise RGB pixel RMSE is **0.188355**; the smallest individual pair is **0.105107**. Historical 32×32 values were 0.11235 and 0.07461, on the same sixteen prompts and eight seeds. Different resolutions and trained models prevent treating the higher pixel variation as improved semantic diversity or quality.

The grids show recurring seed-dependent head structure across different prompts: several columns repeatedly produce similar pose, skin tone and facial details, while hair colors respond more visibly to some captions. This supports the earlier finding that random variation remains stronger than isolated face-shape control. It is a visual observation, not a calibrated semantic accuracy score. Generating these 128 samples took 238.57 seconds (approximately 1.86 seconds per image on this run).

![All prompts 0–3, seeds 0–7](../checkpoints/conditional-quality-64x64-schema82-step5000/diversity/examples-00-03.png)

![All prompts 4–7, seeds 0–7](../checkpoints/conditional-quality-64x64-schema82-step5000/diversity/examples-04-07.png)

![All prompts 8–11, seeds 0–7](../checkpoints/conditional-quality-64x64-schema82-step5000/diversity/examples-08-11.png)

![All prompts 12–15, seeds 0–7](../checkpoints/conditional-quality-64x64-schema82-step5000/diversity/examples-12-15.png)

## Verification and conclusion

The archived verification passes checkpoint and training-artifact checksums, source/manifest hashes, encoding of all 971 ordinary and 303 OOD captions, exact historical KID selections and settings, and balanced OOD groups. It regenerates all eight seeds for the first diversity prompt and reproduces its mean/minimum distances exactly. The remaining fifteen diversity rows were inspected but were not independently regenerated. Reused KID PNG integrity is not audited. The additional fixed second-pair rendering script matches its declared hash. These checks establish provenance and partial deterministic reproduction; they do not independently recompute all KID features or establish semantic correctness.

This endpoint produces recognizable but distorted avatars, has measurable stochastic variation and remains weak at controlling individual face attributes. The measured 64×64 KID does not improve on the historical 32×32 result. Lower validation noise MSE and stronger caption sensitivity alone are insufficient evidence of satisfactory generation. A subsequent training comparison should declare its endpoint and budget before inspecting outputs, and report exposure as well as update count: the current 64×64 run has roughly half the historical 32×32 exposure.
