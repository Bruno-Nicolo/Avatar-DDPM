# Visual baseline for validation shape edits

The fixed full-split conditional model was inspected on seven validation prompts (one per shape) and two seeds, with only the face-shape attribute changed. The [saved evaluation](../checkpoints/conditional-shape-validation-step5000/README.md) preserves the selection, 14 generated pairs, training references, hashes, and review record. The reproducible generation command is:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_shape_visual
```

Selection and edit rules are fixed before sampling. The sheets contain every selected pair; the results are development evidence on validation, not a final test/OOD score. References are three seeded training examples per class. Pair order is stable, and left/right original-versus-edit orientation is seeded and recorded.

## Outcome and limits

The single AI reviewer recorded 12 pairs with no visible face-outline change and two ambiguous pairs; no pair showed a confirmed geometric shape change. Color and hairstyle appeared retained in all 14 pairs. Exact requested-shape matches could not be assigned confidently for any of the 28 blurred generated faces against the seven-class references. Those judgments are recorded as unjudgeable, not incorrect. Retention does not measure whether the original color or hairstyle obeys the prompt.

First-pass judgments were made with target labels hidden, followed by reference/target inspection. The reviewer knew the earlier model results, so this is not a fully blinded independent human evaluation. The machine-readable record identifies the reviewer and each pair's outcomes. Human replication or a second reviewer would strengthen the evidence.

Mean same-seed edit pixel RMSE is 0.00930. It describes pixel sensitivity; it cannot resolve exact class correctness. Seven prompts and two repeated seeds give a small controlled diagnostic, not an exhaustive conditioning score. The result supports weak visible response for this checkpoint without turning uncertain shape labels into a success/failure rate.

## Inspection sheets

The neutral sheets were inspected first:

![Same-seed pairs, seed 0](../checkpoints/conditional-shape-validation-step5000/blind-seed0.png)

![Same-seed pairs, seed 1](../checkpoints/conditional-shape-validation-step5000/blind-seed1.png)

The artifact also contains target-labelled versions and [training references](../checkpoints/conditional-shape-validation-step5000/references.png). Original prompt attributes, edits, orientation, and source filenames are in `selection.json`.

## Next controlled decision

The evaluation is sufficient to preserve a reproducible visual baseline, but its requested-shape scores remain unresolved. Before judging an architectural intervention by a target-match percentage, establish whether reviewers can distinguish the seven real classes at the model's resolution. A small real-image reference calibration would separate limits of visual scoring from limits of generated images. Keep the same validation prompts and seeds for any subsequent model comparison.
