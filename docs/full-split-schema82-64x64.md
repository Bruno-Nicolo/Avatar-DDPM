# Full-data 64×64 learning curve with schema-derived text capacity

This is a fresh training run with the corrected 82-position full-caption encoder. The [earlier 1,000-update experiment](full-split-64x64.md) remains a historical checkpoint with 79 positions. Its weights are not resized or resumed.

## Declared protocol

Train from scratch on all 7,757 training images, validate on all 969 validation images, and stop at exactly 2,000 updates. Use the original split, full eighteen-attribute captions, training-only token mapping, width 64, attention-only conditioning, 100 scaled-linear diffusion steps, AdamW 2e-4, batch size 16, seed 42 and four CPU threads. Keep epoch-end partial batches. The model has 1,287,107 parameters; the extra three position vectors add 192 parameters.

At initialization and steps 500, 1,000, 1,500 and 2,000, measure fixed-corruption MSE over the entire validation split and save all sixteen native fixed-seed samples. Evaluate the declared final checkpoint only, without substituting a checkpoint selected by appearance or validation ranking. Preserve source commit and code hashes before training in the [artifact](../checkpoints/conditional-full-64x64-schema82-step2000/README.md).

Final evaluation compares correct and whole-split cycled captions on all validation images. It also retains the first eight sorted validation prompts, two seeds each, and original/color-edited/shape-edited variants: all 48 images, tensors, pixel distances and paired sheets. Other caption attributes remain fixed. These metrics measure sensitivity, not semantic correctness; no uncalibrated attribute judge supplies accuracy claims.

No test/OOD generations or KID are produced in this training step. Historical test results have already been inspected; they are not a newly blinded benchmark for choosing a training endpoint. Validation remains the development split. This four-epoch endpoint does not establish convergence.

The historical 79-position model has different initialization of the text/attention path, since the positional table changes random-number consumption. Its scores provide descriptive context. Improvement within the new run's fixed validation curve does not isolate a resolution or architecture effect, and noise-loss improvement alone does not demonstrate better sample quality.

## Completed endpoint

All 2,000 updates completed, processing 31,988 examples (4.12376 epochs), including four thirteen-image epoch-end batches. Training/data time was 2,370.65 seconds (39.51 minutes); five full validation passes took 141.38 seconds altogether, and the five sixteen-image grids took 156.46 seconds. Peak process RSS was 1,172.88 MiB. These are measured CPU costs, not extrapolated accelerator performance.

| Update | Full-validation noise MSE |
| --- | ---: |
| 0 | 1.042739 |
| 500 | 0.032800 |
| 1,000 | 0.021739 |
| 1,500 | 0.018994 |
| 2,000 | 0.017761 |

From step 1,000 to 2,000 in this same run, fixed validation MSE decreases by 18.3%. All scheduled grids were inspected without selecting prompts or seeds. The final samples have more coherent face-like masses and cleaner backgrounds than the step-1,000 grid, but eyes, face boundaries and hair remain blurred, displaced or incomplete. Satisfactory generation is not demonstrated; noise MSE is not an image-quality score. The endpoint is also the lowest validation MSE among the scheduled evaluations, but it was fixed prospectively rather than selected afterward.

![All sixteen fixed seeds at step 1,000](../checkpoints/conditional-full-64x64-schema82-step2000/validation-step-001000.png)

![All sixteen fixed seeds at step 2,000](../checkpoints/conditional-full-64x64-schema82-step2000/validation-step-002000.png)

## Text sensitivity

Correct-caption full-validation MSE is 0.01776087324, versus 0.01781045165 with captions cycled over the whole split, a ratio of 1.00279144 (0.279% increase). This is a small point estimate under the fixed corruption protocol, not a significance test or semantic accuracy.

| Mean RGB pixel RMSE, all sixteen prompt/seed pairs | Value |
| --- | ---: |
| Isolated color edit | 0.007672 |
| Isolated shape edit | 0.004485 |
| Seed change, original prompt fixed | 0.245510 |

On the eight fixed validation targets, color-edited/correct noise MSE is 1.000131 and shape-edited/correct MSE is 0.999843. All four paired sheets, containing every original/color/shape variant at both seeds, were inspected. For a given seed, different source captions and edits still produce very similar samples. Outputs remain substantially dominated by the seed. Useful color/shape control and compositional generalization are not established.

The historical 79-position model at 1,000 updates has different text initialization; its differences cannot be attributed solely to the capacity correction or the additional training. Neither KID nor test/OOD semantic accuracy was measured for this new checkpoint.

## Next training step

The validation curve continues to improve and the model has seen only about four epochs. A bounded continuation to 5,000 total updates with unchanged settings would reach roughly ten epochs and preserve a coherent learning curve. Archive the starting checkpoint, declare the endpoint before continuation, and compare all fixed validation samples. This is a proposed next step, not an already completed continuation. The present result does not identify a unique cause of weak text control or justify a particular architecture/loss modification.

## Verification

Source commit/configuration and all production-code hashes match the prospective protocol. The recorded full training/validation IDs and source fingerprints match; batch sizes, four partial batches, 31,988 examples and sampler epoch 4 / next batch 60 are verified. Replaying all 2,000 training timestep/noise draws reaches the exact saved generator state. Whole-validation caption metrics and eight-target edit-noise metrics reproduce exactly; two original-prompt samples reproduce tensor-for-tensor. All 48 edit tensors have the declared shape, finite values and normalized range. Every scheduled validation step is present. No test/OOD generation was performed. The 54-test core suite passed in the preceding capacity-correction commit; production source was unchanged during this artifact-only step. Artifact checksums are generated and verified.

## Subsequent continuation

The [bounded continuation to 5,000 updates](full-split-schema82-continuation-64x64.md) is complete with unchanged settings and exact restoration of training state. The original step-2,000 artifact remains unchanged. See the continuation report for the full learning curve, conditioning metrics, every paired comparison and remaining evaluation limits.
