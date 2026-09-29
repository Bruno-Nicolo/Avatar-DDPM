# Balanced pilot with color, shape, and hair captions

The four-image [factorial overfit](shape-hair-factorial.md) showed that the FiLM denoiser can memorize face-shape edits while keeping a named hairstyle fixed, after 12,000 training updates. This pilot asks whether naming hair helps shape control on **unseen validation images** from the existing 1,024-image balanced training subset. It uses the same 128 validation images and the same 75 training-seen color×shape pairs as the prior [two-attribute pilot](conditioning-intervention.md). Ordinary test and compositional-OOD images remain outside training and model selection.

`prepare_conditioning_pilot` writes a 60-entry, maximum-length-21 vocabulary from the selected training captions with face color, face shape, and hair group. All 128 validation captions encode without unknown tokens; validation text is not used to fit the vocabulary. The pilot manifest has the same SHA-256 as the two-attribute run: `b2b95a7fbea429f93362c248b3c7f6cb3ae298ee76b059b752ac6bd7bf9a955e`.

The controlled comparison uses the same FiLM model, seed 42, batch size 16, AdamW at 2e-4, 100 diffusion steps, and 6,000 optimizer updates. The only changed training input is the caption representation. Its vocabulary and sequence length change accordingly.

```sh
.venv/bin/python -m avatar_diffusion.prepare_conditioning_pilot

.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --conditioning multiscale-film --caption-style face-pair-hair \
  --vocab data/prepared/conditioning-pilot-face-pair-hair-vocab.json \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --steps 6000 --batch-size 16 --samples 2 --device cpu --threads 4 \
  --eval-every 500 --checkpoint-every 500 --log-every 100 \
  --output data/runs/conditioning-pilot-face-pair-hair
```

Both the earlier two-attribute model and this model use the same 32 validation source IDs, seeds 0 and 1, and the same saved real-image attribute judge. A color edit chooses the largest metadata-index difference available with the original shape in training; a shape edit does the analogous operation while preserving color. Hair is unchanged in both edited captions. Index difference is a deterministic metadata rule, not a perceptual distance. The evaluation reads no ordinary test or OOD image pixels.

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/conditioning-pilot-face-pair-hair/checkpoint.pt \
  --manifest data/prepared/conditioning-pilot-manifest.json \
  --probe-manifest data/prepared/manifest.json \
  --validation-only --ordinary 32 \
  --color-edit distant --shape-edit distant \
  --output data/runs/conditioning-pilot-face-pair-hair-validation
```

The fixed 6,000-step gate, set before inspecting the new model's validation generations, requires at least 16/32 shape edits reaching the requested judged shape, at least 16/32 changing judged shape from the original same-seed sample, at least 16/32 color edits reaching the requested color, at least 20/64 original samples matching the requested color, and a shuffled/correct validation noise MSE ratio above 1.03. The visual grid must show shape changes without consistent hairstyle changes. These conditions are stricter than a pixel change alone. Failure keeps the full 7,757-image training run on hold; a pass would justify that next controlled run, followed by untouched test/OOD and FID/KID evaluation.

## Result

The 6,000-step CPU run took 1,181 seconds and saw 96,000 training examples (93.75 passes over the subset). The final validation noise MSE was 0.02030; `best.pt` was saved at step 5,500 with validation MSE 0.01857. The table uses identical 32 validation source IDs and generation seeds for all three evaluations. The earlier two-attribute checkpoint is evaluated again with the same distant edit rule used here. The 5,500-step result is a secondary check selected by validation MSE, not a replacement for the predefined 6,000-step gate.

| Measure | Two attributes, 6,000 | Three attributes, 6,000 | Three attributes, best 5,500 |
| --- | ---: | ---: | ---: |
| Shuffled/correct validation noise MSE | 1.079 | 1.091 | 1.073 |
| Original color correct | 24/64 | 27/64 | 14/64 |
| Original shape correct | 14/64 | 8/64 | 16/64 |
| Color edit reaches target | 16/32 | 16/32 | 17/32 |
| Color edit changes judged class | 32/32 | 32/32 | 32/32 |
| Shape edit reaches target | 0/32 | 0/32 | 6/32 |
| Shape edit changes judged class | 0/32 | 3/32 | 5/32 |
| Mean shape-edit pixel RMSE | 0.0114 | 0.0080 | 0.0158 |
| Mean seed-change pixel RMSE | 0.1587 | 0.1446 | 0.1499 |

The 6,000-step checkpoint fails the shape parts of the gate. The validation-MSE-selected checkpoint also remains far below both 16/32 shape thresholds and loses original-color accuracy. In the saved grids, shape edits are nearly invariant while several hairstyles repeat across different source prompts. Naming hair therefore does not transfer the four-image memorization result to this validation subset. The mean shape-edit pixel change is much smaller than the change caused by switching the generation seed.

The attribute judge reaches 98.44% face-color and 69.53% face-shape accuracy on the 128 real pilot validation images, so its generated-image scores are diagnostic rather than ground truth. The paired pixel changes and visual grids independently support the weak shape-control conclusion. These are development-set comparisons only; ordinary test and compositional OOD sets, FID, and KID remain untouched for this pilot. The full-split conditional training run remains on hold. The next experiment should isolate a stronger face-shape training signal on a small, controlled set before another full run.
