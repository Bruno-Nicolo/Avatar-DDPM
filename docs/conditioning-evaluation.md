# Conditional control on ordinary and compositional prompts

Training, sampling and evaluation use GELU. Frozen historical runs require their original revision; see [course model notes](course-model.md).

This evaluation follows the [conditional training run](conditional.md). It measures whether changing text changes generated 32×32 pixels and the two attributes that define the held-out split. A lower DDPM noise MSE alone is insufficient evidence of prompt control.

## Independent attribute judge

`avatar_diffusion.attribute_probe` trains a small CNN **from random initialization** to predict `face_color` (11 variants) and `face_shape` (7 variants) from real 32×32 images. Its supervision comes from the source CSVs of the **training split only**. Validation images select the best of ten fixed epochs by the sum of the two accuracies; ordinary test and compositional OOD images are loaded only after that checkpoint is fixed. No pretrained image features are used.

```sh
.venv/bin/python -m avatar_diffusion.attribute_probe --epochs 10
```

The following numerical scores describe the historical saved judge; a newly
trained judge needs its own measured validation scores.

The selected epoch was 10. On the 969 real validation images, the judge correctly predicts face color for 98.66% and face shape for 72.65%. Face-shape judgments on generated samples must be interpreted in light of this weaker reference accuracy. The evaluator also reports accuracy on all real ordinary test and OOD images; those results reveal whether the judge transfers to the held-out combinations before its scores are used for model comparison.

The judge's training CLI only exposes `--epochs` and `--output`; it reads the
same standard manifest and raw-data directory as the generator.

## Paired prompt intervention

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint data/runs/conditional-full/checkpoint.pt \
  --probe data/runs/attribute-probe/probe.pt \
  --split test --ordinary 32 \
  --output data/runs/conditioning-evaluation
```

The evaluator exposes five CLI options: `--checkpoint`, `--probe`, `--output`,
`--ordinary` and `--split`. Model, judge and output are explicit choices. Prompt
count controls the evaluation cost, and split selects validation or final testing.
Data paths are fixed to `data/prepared/manifest.json` and
`data/raw/cartoonset10k/`. Prompt selection uses seed 42; generation always uses
seeds 0–7. Test mode adds 16 prompts per held-out pair. These settings are explicit
constants in the module, rather than CLI options.

The historical results below used one seed for each edit and two for the
original (256 samples). The current command uses eight seeds for 64 prompts,
producing 1,536 unique samples. Its aggregates are not the historical result.
Use a fresh output directory when preserving a comparison.

The command selects 32 ordinary test records and 16 records from **each** held-out color–shape pair using Python RNG seed 42 and sorted split IDs. Source metadata yields each structured caption. The evaluator builds two new captions by changing just face color or just face shape to the next variant whose pair appears in training. Everything else in the sentence remains identical.

For every selected record and seed, the evaluator stores four images in this
order: original caption, original caption with the next seed, color edit, shape
edit. Both edits use the current seed. Original images are reused across seed
pairs, so each prompt needs three unique generations per seed.

The generation loop handles one source record at a time. `score_samples` then
adds attribute predictions and pixel distances, and `summarize` averages the
results. An edit succeeds when it reaches a target different from the original
prediction. Preservation compares the other predicted attribute with the
original image. Pixel RMSE is measured on the [0, 1] scale. These definitions and
the generated samples are unchanged by the readability refactor.

The JSON output keeps the exact captions, source IDs, seeds, requested labels,
judge predictions and individual scores. The example grid shows source images,
original generations and edits. Both `--checkpoint` and `--probe` are required:
the model and evaluation judge are chosen explicitly.

The judge was trained on real images. Its accuracy on real test/OOD images does **not** guarantee that its predictions are calibrated on generated images. The paired pixel distances provide a separate, classifier-free measure of text sensitivity, but do not identify whether the change is semantically correct. The contact sheet shows the real source, both original seeds, and paired edits for four prompts per group.

The generated samples are saved under `data/runs/conditioning-evaluation/`, which is ignored by Git. Re-run the evaluation to reproduce the same prompt and seed choices with the same checkpoint and environment.

## Scope relative to the assignment

This step evaluates conditioning on both ordinary and held-out color–shape prompt subsets. It does not claim compositional success from noise MSE or from the four-image memorization test. FID/KID, broader diversity estimates, and report-ready quality comparisons remain separate required work.

## Measured result (2026-09-28)

The evaluation used the completed CPU checkpoint at step 5,000 (413,635 parameters). It generated 256 samples from 64 selected source records in 105.73 seconds, or 0.413 seconds per image. The source split contains 971 ordinary test and 303 OOD images; the metrics below use the selected subsets of 32, 16, and 16 prompts. No test or OOD image was used to fit or select either model.

| Real-image judge accuracy | Ordinary test (971) | OOD pair (0,4), 152 | OOD pair (4,6), 151 |
| --- | ---: | ---: | ---: |
| Face color | 98.35% | 100.00% | 97.35% |
| Face shape | 75.18% | 38.16% | 28.48% |

Color judgments remain reliable on real images in both held-out pairs. Shape judgments on OOD images are too inaccurate to serve as a dependable success or failure rate for generated OOD shapes. They are retained in the machine-readable results with this limitation.

| Generated diagnostic | Ordinary (32 prompts) | OOD (0,4), 16 prompts | OOD (4,6), 16 prompts |
| --- | ---: | ---: | ---: |
| Original prompt: judged color match, two seeds | 10.94% | 0% | 0% |
| Original prompt: judged shape match, two seeds | 25.00% | 50.00% | 0% |
| Color edit changes judged color, seed 0 | 3.13% | 0% | 0% |
| Shape edit changes judged shape, seed 0 | 0% | 0% | 0% |
| Mean color-edit pixel RMSE | 0.00949 | 0.00410 | 0.00345 |
| Mean shape-edit pixel RMSE | 0.00509 | 0.00225 | 0.00480 |
| Mean seed-change pixel RMSE | 0.12940 | 0.13024 | 0.12805 |

Pixel RMSE uses RGB values in `[0,1]`. The face-color judge calls all 64 seed-0 original generations color 2 or 3; it calls all 64 shape 4. This concentration, the near-zero response to single-attribute edits, and the much larger response to seed changes support the conclusion that the 5,000-step model has weak text control. The OOD face-shape accuracy numbers above are not evidence that the model generalizes to those combinations.

The result is a negative answer for this checkpoint and sampling protocol, not proof that the architecture can never learn composition. The four-image test showed it can memorize caption–image pairs; this full-split test shows that this training run mainly captures the marginal avatar distribution. The appropriate next change is a focused conditioning intervention tested first on a small subset, followed by a new full run only if fixed-seed prompt sensitivity improves.

Files: `data/runs/conditioning-evaluation/metrics.json` contains all selected IDs, captions, predictions, and measured distances; `examples.png` shows paired outputs; `samples.pt` preserves the 256 generated tensors. The judge checkpoint and validation history are under `data/runs/attribute-probe/`.

The [versioned full-split checkpoint and evaluation](../checkpoints/conditional-full-32x32-step5000/README.md) preserve this negative result for comparisons with later conditioning mechanisms.

## Validation protocol for improvement experiments (2026-10-09)

The evaluator now defaults to validation and eight generation seeds. It reads
only training metadata and validation records in this mode. Test and OOD
evaluation requires `--split test`; it must follow model selection.

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint checkpoints/conditional-full-32x32-step5000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --split validation --ordinary 16 --seeds 0 1 2 3 4 5 6 7 \
  --output data/runs/improvement-validation-baseline
```

For each prompt and seed, the evaluator generates the original, a color edit,
and a shape edit. The original at the next seed supplies the diversity comparison;
cached original samples prevent duplicate sampling. `samples.pt` retains four
entries per row for the contact-sheet layout, including this reused original;
`unique_samples` counts the three distinct generations per prompt and seed.
Rows record both seeds, captions, labels and predictions. Interventions choose
alternate combinations present in the actual checkpoint's training subset.

An edit succeeds only when the prediction moves to the edited target. An
original that already predicts that target does not count as a successful edit.
Preservation scores compare the unedited attribute before and after the edit;
they do not establish that the preserved value is correct. They are restricted
to color and shape because these are the attributes supported by the current
independent judge. Seeds of one prompt are correlated, not independent prompts.

The [frozen baseline summary](../experiments/results/validation-baseline.json)
contains selected validation IDs, seeds, checkpoint hashes and metrics:
16 prompts, 384 unique generations; original color accuracy 5.47%, original
shape accuracy 12.50%, successful color edits 0%, successful shape edits 0%.
Color edits preserve the predicted shape in 94.53% of cases; shape edits
preserve the predicted color in 98.44%. These high preservation scores occur
alongside failed edits and therefore do not demonstrate good conditioning.

This validation panel is for development. Its scores must not be reported as
final test performance. The original historical tables above retain their
earlier two-seed protocol.
