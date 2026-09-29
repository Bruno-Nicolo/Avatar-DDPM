# Hair-balanced conditioning pilot

This snapshot preserves the [selection protocol and validation results](../../docs/conditioning-hair-balanced-pilot.md). `manifest.json` selects 1,024 training and 128 validation images. It holds the same 75 color×shape training quotas and 128 validation IDs as the [preceding pilot](../conditioning-pilot-face-pair-hair-step6000/README.md), while weighting training-image selection by inverse hair-group frequency. `vocab.json` is fitted on the new training captions.

The model was trained from scratch for 6,000 steps on CPU. `step6000.pt` is the predefined gate checkpoint; `step5500.pt` has the minimum validation noise MSE and is a secondary check. Both evaluation JSON files and contact sheets use the same 32 validation source IDs and seeds 0 and 1 as the preceding pilot. The final model reaches 19/32 edited color targets but only 4/32 edited shape targets and changes judged shape in 1/32 pairs. It fails the shape-control gate. The 5,500-step model also fails.

`real-shapes-audit.png` shows seven real training images at face color 6 for each of two hair groups, all preprocessed to 32×32 and enlarged with nearest-neighbor interpolation. Hair, accessories, and other attributes vary within each row; it is an inspection grid, not a controlled shape-only comparison. `SHA256SUMS` covers every other file here. No ordinary test or OOD images were used to select these checkpoints.

From the repository root, reproduce the final validation evaluation with:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint checkpoints/conditioning-pilot-hair-balanced-step6000/step6000.pt \
  --manifest checkpoints/conditioning-pilot-hair-balanced-step6000/manifest.json \
  --probe-manifest data/prepared/manifest.json \
  --validation-only --ordinary 32 \
  --color-edit distant --shape-edit distant \
  --output data/runs/reproduced-hair-balanced-pilot
```
