# Matched two-shape diagnostic

The first [two-shape overfit](shape-overfit.md) mapped each shape word to a visually different group of avatars. Hair and glasses changed with the word, so that test could not isolate face shape. This run keeps color 6, shapes 0 and 5, the same model and training schedule, and the same four validation images. It changes only the four selected training images.

`prepare_shape_overfit --selection matched-hair` pairs one image of each shape with the same hair group and hair color, requiring no glasses or facial hair. It chooses the lowest metadata mismatch count among the remaining attributes, then selects two distinct hair groups. In this dataset those are a high bun with hair color 9 and short side swept hair with hair color 3. Each hairstyle and hair color occurs once with each shape. All four selected real images are classified correctly for shape and color by the saved attribute judge. The matching uses only training metadata; no validation, test, or OOD data enters the choice of training examples or vocabulary.

```sh
.venv/bin/python -m avatar_diffusion.prepare_shape_overfit \
  --selection matched-hair \
  --output data/prepared/shape-matched-manifest.json \
  --vocab data/prepared/shape-matched-vocab.json

.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --conditioning multiscale-film --caption-style face-pair \
  --vocab data/prepared/shape-matched-vocab.json \
  --manifest data/prepared/shape-matched-manifest.json \
  --steps 8000 --batch-size 4 --samples 2 --device cpu --threads 4 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 500 \
  --output data/runs/shape-matched-overfit

.venv/bin/python -m avatar_diffusion.evaluate_shape_overfit \
  --checkpoint data/runs/shape-matched-overfit/checkpoint.pt \
  --output data/runs/shape-matched-overfit-evaluation --count 16
```

The predefined quantitative gate is the same as in the first overfit check: at least 24/32 judged generated shapes match their prompts, at least 12/16 same-seed prompt pairs change judged shape, at least 24/32 generated colors remain class 6, and wrong-shape captions increase fixed-corruption noise MSE by at least 10%. The generated contact sheet must also be inspected for hairstyle and accessory changes. Even a pass demonstrates tiny-set association; the balanced 1,024-image pilot is the next generalization check.

## Measured result

The matched run used the same 422,531-parameter model initialization, 15-entry training vocabulary, seed, optimizer, batch size, four validation IDs, and 8,000-step schedule as the first two-shape overfit. Only the four training IDs changed. Training took 328.32 seconds on CPU, with 319.92 MiB peak process RSS. The step-8,000 validation noise MSE was 0.002744, lower than the first run's 0.003447.

| Diagnostic | First selection, 8k | Matched hair, 4k | Matched hair, 8k |
| --- | ---: | ---: | ---: |
| Generated images judged as requested shape | 30/32 | 13/32 | 9/32 |
| Same-seed prompts changing judged shape | 16/16 | 2/16 | 6/16 |
| Generated images judged as color 6 | 14/32 | 1/32 | 2/32 |
| Wrong/correct shape-caption noise MSE ratio | 2.83 | 1.53 | 3.46 |
| Same-seed shape-edit pixel RMSE | 0.361 | 0.049 | 0.055 |
| Seed-change pixel RMSE | 0.044 | 0.110 | 0.115 |

The matched run fails the predeclared shape and color thresholds. Its final visual samples barely change between shape prompts at a fixed seed. The independent real-image judge labels all four matched training images and four unchanged validation images correctly; its low generated-image accuracy can still be affected by generated-image artifacts. The much smaller fixed-seed pixel change and visual similarity support the same negative conclusion without relying solely on the judge. Swapping shape captions raises denoising MSE on training images, but lower MSE and greater sensitivity to wrong text do not imply that reverse sampling follows the requested shape.

Balancing hair group, hair color, glasses, and facial hair removed the apparent two-class sampling response seen in the first tiny run. The matched set has two distinct hair styles within **each** shape, but each training caption names only color and shape. That makes two visually different targets share each caption. A controlled next test should name hair group in the captions for this 2×2 shape–hair set, then compare shape edits while holding the hair description and seed fixed. The full-split run remains on hold.

The [versioned matched checkpoint](../checkpoints/shape-matched-overfit-step8000/README.md) saves the exact model, data selection, metrics, and examples.
