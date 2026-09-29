# Two-shape conditioning check

The [conditioning pilot](conditioning-intervention.md) learned some face-color response but changed the judged face shape in only 4/32 validation edits. This diagnostic asks whether the current text encoder and FiLM U-Net can distinguish two shape words at all when color is held fixed.

`prepare_shape_overfit` selects the lexically first two training and two validation images for each of two combinations: face color 6 with shape 0 (pointed) and face color 6 with shape 5 (round). It leaves the test and OOD records out of training and fits a 15-token vocabulary from the four training captions only. The saved full-split attribute judge classifies all eight selected real images by their metadata face shape and color. The selection is deterministic; it is an architectural diagnostic, not an unbiased generalization estimate. Other visual features, including hair, vary between the four training avatars.

```sh
.venv/bin/python -m avatar_diffusion.prepare_shape_overfit

.venv/bin/python -m avatar_diffusion.train_unconditional \
  --conditional --conditioning multiscale-film --caption-style face-pair \
  --vocab data/prepared/shape-overfit-vocab.json \
  --manifest data/prepared/shape-overfit-manifest.json \
  --steps 8000 --batch-size 4 --samples 2 --device cpu --threads 4 \
  --eval-every 1000 --checkpoint-every 1000 --log-every 500 \
  --output data/runs/shape-overfit-film

.venv/bin/python -m avatar_diffusion.evaluate_shape_overfit \
  --checkpoint data/runs/shape-overfit-film/checkpoint.pt \
  --output data/runs/shape-overfit-evaluation --count 16
```

The evaluator samples each of the two prompts with seeds 0–15. It compares the judged face shape at identical seeds, checks whether each generation matches its requested shape, and reports whether the common color remains recognizable. It also compares noise MSE on the four training images with correct versus swapped shape captions using identical corruption. Pixel RMSE between same-seed prompt edits is reported beside seed-change RMSE and visual examples. The shape judge was trained on real images and has 69.5% accuracy over the full pilot validation subset, so generated-image classifications require visual confirmation.

Before inspecting generated samples, the diagnostic success criterion is: at least 24/32 generations match the requested shape, at least 12/16 paired seeds change judged shape between prompts, at least 24/32 preserve color 6, and swapped-caption MSE exceeds correct-caption MSE by at least 10%. A success would establish tiny-set capacity only; the next check would repeat on the balanced pilot validation subset. A failure would call for a revised shape-conditioning mechanism before another full-split run.

## Measured result at step 8,000

The CPU run used 422,531 parameters, four training images, four separate validation images, batch size 4, seed 42, and 100 diffusion steps. It completed 8,000 optimizer updates in 334.29 training seconds, with peak process RSS of 325.73 MiB. Noise MSE on the four validation images fell from 1.191355 to 0.003447. The evaluator used the final checkpoint, which also had the lowest validation MSE.

| Diagnostic | Step 4,000 | Step 8,000 |
| --- | ---: | ---: |
| Generated images judged as requested shape | 11/32 | 30/32 |
| Same-seed prompt pairs changing judged shape | 12/16 | 16/16 |
| Generated images judged as common color 6 | 4/32 | 14/32 |
| Wrong/correct shape-caption noise MSE ratio | 1.44 | 2.83 |
| Same-seed shape-edit pixel RMSE | 0.186 | 0.361 |
| Seed-change pixel RMSE | 0.140 | 0.044 |

The shape-match, paired-change, and caption-sensitivity criteria pass. The predeclared color-retention criterion fails, so the experiment does **not** pass its full gate. All eight selected real images are classified correctly by the saved judge for both color and shape, but it labels only 14/32 generated images as color 6. Visual inspection shows peach-colored faces in many of the rejected generations, indicating that generated-image color classification may be affected by rendering artifacts.

The sample grid also shows a stronger limitation: switching the shape word changes hairstyle and glasses along with the apparent face outline. The four source avatars contain those correlated differences, and the short captions omit them. This experiment establishes that the architecture can memorize two caption-associated avatar groups; it does not establish independent face-shape control. The next controlled test should reduce this visual confounding or add a shape-specific training signal, then measure both shape and color on the balanced validation pilot before considering a full run.

The [versioned step-8,000 snapshot](../checkpoints/shape-overfit-step8000/README.md) includes the exact checkpoint, manifest, vocabulary, metrics, visual examples, and checksums.
