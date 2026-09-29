# Hair-balanced shape-control pilot

The [three-attribute pilot](conditioning-three-attribute-pilot.md) failed the predefined face-shape edit gate on its 1,024-image subset. Before changing the model again, this experiment changes only which **training images** are selected. The FiLM architecture, caption fields (face color, face shape, hair), optimizer, 6,000-step budget, training seed, validation source IDs, and paired evaluation protocol remain fixed. The vocabulary is rebuilt from the new training subset; it has the same 60 tokens and maximum length of 21 as the preceding pilot, although token indices can differ because training frequencies change.

## Data audit and selection

The previous subset is nearly balanced by face shape (136–153 examples per class), but its 16 named hair groups range from 8 to 220 examples. It covers 106 of the 112 possible shape×hair-group cells. In the full training split, every cell occurs and the rarest contains six images. The independent attribute judge reaches 69.53% shape accuracy on the 128 pilot validation images and 72.65% on all 969 real validation images. On the latter set, accuracy varies from 52.9% for shape 6 to 93.8% for shape 4. Its generated-image labels require a visual and paired-pixel check.

Within each of the 75 training-seen color×shape pairs, the selector keeps the **same quota** as the preceding pilot. It samples without replacement using a seeded exponential race with each image weighted by the inverse frequency of its named hair group in the full training split. It copies the prior 128 validation IDs exactly. Test and compositional-OOD assignments are copied from the source manifest and are not read during training or model selection.

```sh
.venv/bin/python -m avatar_diffusion.prepare_conditioning_pilot \
  --hair-balance \
  --validation-manifest data/prepared/conditioning-pilot-manifest.json \
  --output data/prepared/conditioning-pilot-hair-balanced-manifest.json \
  --face-pair-vocab data/prepared/conditioning-pilot-hair-balanced-face-pair-vocab.json \
  --face-pair-hair-vocab data/prepared/conditioning-pilot-hair-balanced-vocab.json
```

The resulting training subset has 45–91 examples per hair group and covers all 112 shape×hair-group cells, with at least three examples in each. Its manifest SHA-256 is `6afa7f50df6ea50355bcca568b5cde29300d18706ba43e66881f30fffbf9f8c8`.

## Fixed experiment and decision

Train from scratch for 6,000 updates with the previous three-attribute command, replacing only the manifest, vocabulary, and output paths. Evaluate the final checkpoint on the same 32 validation IDs, seeds 0 and 1, and distant color/shape edits. Compare against the saved three-attribute 6,000-step baseline. The predefined gate remains: at least 16/32 shape edits reach the requested judged shape, at least 16/32 change the judged shape, at least 16/32 color edits reach the requested color, at least 20/64 original images match the requested color, shuffled/correct validation noise MSE exceeds 1.03, and visual shape changes do not consistently alter hair. The 5,500-step or another validation-MSE-best checkpoint may be inspected secondarily but cannot replace the final-step gate.

If the gate fails, stop shape-control experiments and finish the assignment's required FID/KID, diversity, report, and demo using the existing full-split conditional baseline. The new pilot is development evidence; ordinary test and OOD records remain reserved for the fixed final evaluation.

## Measured result

The new model saw 96,000 training examples in 1,125 CPU training seconds. Its final validation noise MSE is 0.01889; the minimum, 0.01850, occurred at step 5,500. The table compares the same 32 validation source IDs, two original seeds, single-seed edits, attribute judge, and edit rules. The preceding pilot's 6,000-step result is the controlled reference. The new 5,500-step result is a secondary validation-MSE-selected check.

| Validation diagnostic | Previous subset, 6,000 | Hair-balanced subset, 6,000 | Hair-balanced, best 5,500 |
| --- | ---: | ---: | ---: |
| Shuffled/correct validation noise MSE | 1.091 | 1.080 | 1.057 |
| Original color correct | 27/64 | 29/64 | 13/64 |
| Original shape correct | 8/64 | 11/64 | 11/64 |
| Color edit reaches target | 16/32 | 19/32 | 16/32 |
| Color edit changes judged class | 32/32 | 32/32 | 32/32 |
| Shape edit reaches target | 0/32 | 4/32 | 1/32 |
| Shape edit changes judged class | 3/32 | 1/32 | 2/32 |
| Mean shape-edit pixel RMSE | 0.0080 | 0.0112 | 0.0181 |
| Mean seed-change pixel RMSE | 0.1446 | 0.1387 | 0.1675 |

The final checkpoint passes the color and noise-MSE thresholds but fails both predefined shape thresholds. A few shape-edit images are judged as the requested class without the class changing from the original same-seed sample; **target accuracy alone does not establish control**. The shape-edit pixel distance remains small beside the seed-change distance, and the contact sheets show nearly invariant faces and recurring hairstyles under shape edits. The validation-MSE-selected checkpoint also fails, with worse original-color accuracy. Hair balancing improved the subset's coverage and some color measurements, but did not solve shape control. Stop further shape-control pilots under this plan. These figures do not evaluate ordinary test or OOD generalization.
