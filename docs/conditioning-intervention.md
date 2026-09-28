# Multiscale text-conditioning experiment

The first full-split conditional checkpoint reached noise MSE 0.018183 but had weak prompt control on ordinary and compositional prompts. Its model and negative evaluation are preserved in the [versioned 5,000-step snapshot](../checkpoints/conditional-full-32x32-step5000/README.md).

## Controlled architecture change

The attention-only model injects token context through cross-attention at 8×8. The new `multiscale-film` variant retains that attention and additionally uses the masked mean of the encoded valid tokens to predict a scale and shift for each residual feature map at 32×32 and 16×16, on both down and up paths. Each projection is initialized to zero, so its modulation starts as an identity transform; the parameters and text encoder are then trained jointly from scratch. The unconditional U-Net and saved attention-only models remain loadable for the comparison.

## Diverse pilot subset

```sh
.venv/bin/python -m avatar_diffusion.prepare_conditioning_pilot
```

The pilot manifest selects 1,024 training images with equal quotas across all 75 color–shape pairs that occur in the original training split (13 or 14 images per pair). It selects 128 validation images with seed 42. All 971 ordinary test and 303 OOD records remain unchanged and excluded from training. The original training-only vocabulary is reused; no test/OOD text is fitted. The manifest is written under ignored `data/prepared/` and stores the source manifest hash, selection seed, and counts.

Use identical seeds, optimizer, batch size, schedule, train/validation subset, and 1,000 steps for both models:

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --conditioning attention \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --steps 1000 --batch-size 16 --samples 2 --device cpu --threads 4 \
  --eval-every 500 --checkpoint-every 500 --log-every 100 \
  --output data/runs/conditioning-pilot-attention

.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --conditioning multiscale-film \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --steps 1000 --batch-size 16 --samples 2 --device cpu --threads 4 \
  --eval-every 500 --checkpoint-every 500 --log-every 100 \
  --output data/runs/conditioning-pilot-film
```

The comparison uses the saved attribute judge fitted on the original full training split, with the same ordinary/OOD prompt choices and seeds for both models. `--probe-manifest` verifies that the pilot retained test and OOD records without changed assignments. The checkpoint loader selects the architecture specified in each checkpoint; no migration occurs.

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/conditioning-pilot-attention/checkpoint.pt \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --probe-manifest data/prepared/manifest.json \
  --output data/runs/conditioning-pilot-attention-evaluation

.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/conditioning-pilot-film/checkpoint.pt \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --probe-manifest data/prepared/manifest.json \
  --output data/runs/conditioning-pilot-film-evaluation
```

The decision is based on fixed-seed prompt edits and judged face-color responses. The evaluator also compares correct versus cyclically shuffled validation captions on identical seeded corruptions, and reports fixed validation noise MSE and real-image judge accuracy alongside them. Pixel change alone cannot establish correct semantic control. The pilot is a screening test; a full-split retraining is justified only if the modified model controls attributes more clearly on held-out prompts than the attention-only model.

## Full-caption pilot result at step 3,000

Both models used the same 1,024 training and 128 validation images, batch size 16, seed 42, 100 diffusion timesteps, and 3,000 updates. Each saw 48,000 training examples with repeat visits. The first 1,000 steps were followed by exact checkpoint continuation to 3,000.

| Diagnostic | 8×8 attention | Multiscale FiLM |
| --- | ---: | ---: |
| Parameters | 413,635 | 434,435 |
| Validation noise MSE | 0.024740 | 0.023780 |
| Shuffled/correct caption MSE ratio | 0.99974 | 1.00083 |
| Ordinary test color-edit prediction changes, 32 prompts | 0/32 | 0/32 |
| Ordinary test color-edit mean pixel RMSE | 0.00366 | 0.00388 |
| Ordinary test seed-change mean pixel RMSE | 0.16122 | 0.18247 |

Both models were evaluated on the same 32 ordinary and 32 OOD prompt records, with the same seeds and the attribute judge saved with the previous full-split evaluation. A color-only text edit never changed the judged color in either model. FiLM changes some judged shapes, but shape-edit target accuracy on ordinary prompts is 15.63% and the shape judge itself is unreliable on the OOD pairs. Visual examples are almost invariant to the text edits. The 3.9% lower noise MSE of FiLM does not establish semantic control; this pilot **does not pass** the gate for another full 7,757-image run.

The editable run outputs are `data/runs/conditioning-pilot-attention[-evaluation]/` and `data/runs/conditioning-pilot-film[-evaluation]/`. They remain ignored by Git. The pilot manifest is reproducibly generated by the command above.

## Focused caption diagnostic

The first two pilots use descriptions of all 18 metadata fields, up to 79 tokens. To test whether that long, mostly shared text dilutes the face-color/face-shape signal, the next pilot uses short captions containing only those **two** attributes. This remains a multi-attribute text task and directly targets the assignment's held-out composition split. The new vocabulary is fitted from the 1,024 selected **training** captions; individual held-out color and shape words occur in that training vocabulary, while their OOD combinations do not.

`prepare_conditioning_pilot` also writes `data/prepared/conditioning-pilot-face-pair-vocab.json`. The generated manifest is byte-identical to the one used above. The changed experiment uses the same FiLM architecture, data, seed, optimizer, and schedule. Only the caption representation and resulting text-encoder sequence length differ.

```sh
.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --conditioning multiscale-film --caption-style face-pair \
  --vocab data/prepared/conditioning-pilot-face-pair-vocab.json \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --steps 1000 --batch-size 16 --samples 2 --device cpu --threads 4 \
  --eval-every 500 --checkpoint-every 500 --log-every 100 \
  --output data/runs/conditioning-pilot-face-pair
```

The prompt-evaluation command accepts this checkpoint without changing the seed or selected prompt records. It reads the caption style from the checkpoint and generates both original and edited descriptions with the two selected fields.

## Short-caption pilot at step 3,000

The two-attribute caption uses 33 training-only vocabulary entries and a maximum of 15 tokens, including BOS/EOS; the full caption uses 135 entries and up to 79 tokens. Both descriptions are deterministic from the same metadata. The FiLM model has 423,811 parameters under the shorter vocabulary.

| Diagnostic | FiLM with 18 attributes | FiLM with face color + shape |
| --- | ---: | ---: |
| Validation noise MSE | 0.023780 | 0.023745 |
| Shuffled/correct validation MSE ratio | 1.00083 | 1.01279 |
| Ordinary test color-edit prediction changes, 32 prompts | 0/32 | 10/32 |
| Ordinary test color-edit target accuracy, 32 prompts | 4/32 | 4/32 |
| Ordinary test color-edit mean pixel RMSE | 0.00388 | 0.03022 |
| Ordinary test shape-edit prediction changes | 7/32 | 0/32 |

Shorter text gives the denoiser a measurable color signal, including on the exploratory OOD prompts, but it rarely reaches the requested edited color. Shape control has not emerged. The generated avatars at this stage are still soft, so classifier scores on generated images require visual inspection and the real-image judge accuracy in the preceding evaluation. The same short-caption pilot was continued to 6,000 steps using exact checkpoint continuation.

## Development and final evaluation boundary

The ordinary/OOD prompt sets above are **exploratory development probes** used to identify the failure mode of the first full model and the two 3,000-step pilots. They must not be reused as an unbiased final test after selecting a model. For the remaining short-caption pilot, the training decision uses a newly added validation-only mode:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/conditioning-pilot-face-pair/checkpoint.pt \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --probe-manifest data/prepared/manifest.json \
  --validation-only --ordinary 32 \
  --output data/runs/conditioning-pilot-face-pair-validation
```

This reads no ordinary test or OOD image pixels. If a later model is selected for final reporting, its ordinary/OOD evaluation should use records that were not included in the development probes, with the selection fixed before inspecting outputs. The split-level OOD composition categories are known by design; image-level withholding still matters for sample-based estimates.

## Validation result and training decision

The short-caption pilot ran for 6,000 optimizer steps. Its lowest validation noise MSE occurred at step 5,500, so the paired sample comparison below uses `best.pt`. At step 6,000, validation MSE had risen to 0.020105, and the adjacent color edit reached the requested color in only 2/32 validation prompts. The step-5,500 snapshot reached 0.018835 MSE and 9/32 on the same adjacent edit. The step-5,500 checkpoint was selected by validation MSE; all semantic checks on these validation prompts remain development evidence.

For a second, larger color intervention, `--color-edit distant` selects the training-seen color variant with the largest **metadata index difference** from the requested color while holding the shape and random seed fixed. Metadata index distance is not a measured perceptual color distance. The three checkpoints below used the same 32 validation records, seeds, attribute judge, and edit rule:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/conditioning-pilot-face-pair/best.pt \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --probe-manifest data/prepared/manifest.json \
  --validation-only --ordinary 32 --color-edit distant \
  --output data/runs/conditioning-pilot-face-pair-best-distant-validation
```

Replace `--checkpoint` and `--output` with the `conditioning-pilot-attention` and `conditioning-pilot-film` 3,000-step paths for the two full-caption comparisons.

| Validation diagnostic | Attention, full caption, 3k | FiLM, full caption, 3k | FiLM, face pair, best 5.5k |
| --- | ---: | ---: | ---: |
| Validation noise MSE | 0.024740 | 0.023780 | 0.018835 |
| Shuffled/correct caption MSE ratio | 0.99974 | 1.00083 | 1.06392 |
| Original color accuracy, 64 samples | 10/64 | 6/64 | 20/64 |
| Distant color edit changes predicted class | 0/32 | 0/32 | 32/32 |
| Distant color edit reaches requested class | 3/32 | 16/32 | 19/32 |
| Shape edit changes predicted class | 0/32 | 2/32 | 4/32 |
| Color-edit pixel RMSE | 0.00608 | 0.00722 | 0.12120 |
| Seed-change pixel RMSE | 0.16166 | 0.18273 | 0.19972 |

The full-caption FiLM model predicts color class 0 for every original sample, so its 16/32 edited-color matches occur without a class change and do not indicate control. The face-pair model instead reacts strongly to color words. The judge classifies 98.44% of the 128 real pilot-validation face colors correctly, but generated images are softer and repeat similar faces; the generated-image accuracy is therefore an approximate diagnostic. The same model still gets most original colors wrong, and changing the shape word almost never changes the generated shape. Its color signal is real but insufficient to answer the assignment's compositional color–shape question. **Do not launch another full-split training run with this checkpoint yet.** The next model change should target shape control and check both attributes on validation before spending the full training budget. FID/KID, full-run diversity, and untouched final test/OOD evaluation are still pending.

The [versioned pilot snapshot](../checkpoints/conditioning-pilot-face-pair-step5500/README.md) preserves all three comparison checkpoints, the selected pilot manifest and vocabulary, paired validation metrics, visual examples, and checksums.
