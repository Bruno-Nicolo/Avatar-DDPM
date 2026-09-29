# Two-shape, two-hair caption test

The [matched two-shape run](shape-matched-overfit.md) used a balanced 2×2 grid of shape and hair groups, but each pair of different hairstyles shared the same color-and-shape caption. Fixed-seed samples barely changed when the shape word changed. This test keeps the **same four training images and four validation images** and adds the hair group to each training caption. The four captions now name all four shape×hair combinations. Both the text encoder and denoiser start from random initialization again.

```sh
.venv/bin/python -m avatar_diffusion.prepare_shape_overfit \
  --selection matched-hair --caption-style face-pair-hair \
  --output data/prepared/shape-matched-hair-manifest.json \
  --vocab data/prepared/shape-matched-hair-vocab.json

.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --conditioning multiscale-film --caption-style face-pair-hair \
  --vocab data/prepared/shape-matched-hair-vocab.json \
  --manifest data/prepared/shape-matched-hair-manifest.json \
  --steps 8000 --batch-size 4 --samples 2 --device cpu --threads 4 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 500 \
  --output data/runs/shape-hair-factorial-overfit

.venv/bin/python -m avatar_diffusion.evaluate_shape_hair \
  --checkpoint data/runs/shape-hair-factorial-overfit/checkpoint.pt \
  --output data/runs/shape-hair-factorial-evaluation --count 16
```

The 22-entry vocabulary comes only from the four training captions. Hair variants in the same metadata group map to the same phrase. Some of the four validation hair groups are absent from that tiny vocabulary, so validation noise MSE is a training diagnostic and is not directly comparable to the previous face-pair run. No test or OOD records are read for training or model selection.

The evaluator generates all four prompts with seeds 0–15. For each of the two hair phrases, it changes only the shape word at a fixed seed and measures judged shape accuracy, class changes, and pixel RMSE. It also checks the common color, nearest training target, and fixed-corruption noise MSE after swapping shape or hair words separately. The saved attribute judge has 69.5% shape accuracy over the full pilot validation subset; generated-image scores must be compared with the visual grid.

Before inspecting final samples, the tiny-set gate is at least 48/64 generated images judged as the requested shape, 24/32 fixed-hair and fixed-seed shape edits changing judged shape, 48/64 generated colors judged as class 6, and shape-swapped caption MSE at least 10% above correct-caption MSE. The grid should keep the hairstyle approximately stable within each shape edit. Passing this gate would justify a balanced pilot, not a full-split run.

## Predefined result at step 8,000

The run used 423,363 parameters and 334.18 CPU training seconds. The four-image validation noise MSE reached 0.002495; its hair words partly fall outside the tiny training vocabulary. On the four training targets, correct-caption noise MSE was 0.003633, versus 0.018069 after swapping only the shape word and 0.019213 after swapping only the hair phrase. Both attributes affect the denoising prediction.

| Diagnostic | Result |
| --- | ---: |
| Generated shape matches requested shape | 31/64 |
| Same-hair, same-seed shape edits change judged shape | 22/32 |
| Generated color judged as class 6 | 4/64 |
| Requested training target is nearest in foreground pixels | 47/64 |
| Requested target passes conservative matching radius | 9/64 |
| Shape-swapped/correct noise MSE ratio | 4.97 |
| Hair-swapped/correct noise MSE ratio | 5.29 |
| Shape-edit pixel RMSE | 0.052 |
| Hair-edit pixel RMSE | 0.097 |
| Seed-change pixel RMSE | 0.094 |

The run fails the predefined sampling gate for shape, color, and target matching. The fixed-hair pairs generally keep the same hairstyle in the visual grid, but many generated faces retain visible noise and shape differences are subtle. This is stronger evidence for text use during denoising than for reliable control in reverse sampling. A fixed-seed sample does not always approach its requested target despite the four unique captions.

An exact checkpoint continuation to step 12,000 is an **exploratory follow-up** to check whether this is primarily incomplete tiny-set training. It does not change the predefined step-8,000 result.

## Exploratory continuation to step 12,000

The continuation reused the saved optimizer, random states, and sampler cursor. Total CPU training time across both segments was 493.95 seconds. The final four-image validation noise MSE was 0.002782; its minimum remained 0.002495 at step 8,000. The step-12,000 checkpoint is therefore selected by this **training-set overfit diagnostic**, not by validation MSE. It is a demonstration of capacity on seen captions and targets.

| Diagnostic | Step 8,000 | Step 12,000 |
| --- | ---: | ---: |
| Generated shape matches requested shape | 31/64 | 58/64 |
| Fixed-hair, fixed-seed shape edits change judged shape | 22/32 | 32/32 |
| Generated color judged as class 6 | 4/64 | 51/64 |
| Requested target is nearest | 47/64 | 64/64 |
| Requested target passes matching radius | 9/64 | 50/64 |
| Shape-swapped/correct noise MSE ratio | 4.97 | 10.22 |
| Hair-swapped/correct noise MSE ratio | 5.29 | 10.54 |
| Shape-edit pixel RMSE | 0.052 | 0.064 |
| Hair-edit pixel RMSE | 0.097 | 0.125 |
| Seed-change pixel RMSE | 0.094 | 0.048 |

The exploratory 12,000-step checkpoint meets the numerical thresholds fixed for the tiny-set diagnostic. In the visual grid, hair remains approximately stable within each fixed-hair shape edit, while the face outline and features change. The 8,000-step gate failure remains the predeclared outcome. The later success shows that the current model can memorize this complete two-attribute grid when both visual variables are named and training continues longer. It does not show control on unseen images, other hair groups, or held-out color–shape combinations.

The next stage is a balanced training pilot with captions containing color, shape, and hair, evaluated on validation-only prompt edits before another full-split run. The pilot vocabulary must be built from its training records, and its schedule and gate must be fixed before inspecting validation generations.

The [versioned factorial snapshot](../checkpoints/shape-hair-factorial-step12000/README.md) includes the step-8,000 and step-12,000 checkpoints, paired metrics, images, data selection, vocabulary, and checksums.
