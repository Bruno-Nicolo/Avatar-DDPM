# Balanced three-attribute conditioning pilot

This snapshot preserves the [pilot protocol and results](../../docs/conditioning-three-attribute-pilot.md). The 1,024-image training subset, 128-image validation subset, and color×shape split are defined in `manifest.json`. Both vocabularies were fitted on their respective training captions. The two-attribute model and three-attribute model were trained from scratch for 6,000 updates with the same seed and optimization settings; `face-pair-hair-step5500.pt` is the three-attribute checkpoint selected by validation noise MSE.

The three validation metric files and contact sheets use the same 32 validation source IDs and seeds 0 and 1. Color and shape edits use the deterministic distant metadata-index policy. The 6,000-step three-attribute model reaches 16/32 edited color targets but 0/32 edited shape targets, so it fails the predefined gate for a full-split run. The 5,500-step model reaches 6/32 edited shape targets in a secondary check and also fails the shape threshold.

`training-metrics.json` records the 1,181-second CPU training run. The evaluation JSON files include model and attribute-judge hashes, per-source predictions, and caption-effect measurements. `SHA256SUMS` covers every other file in this directory. The ordinary test and compositional OOD sets were not evaluated in this pilot.

From the repository root, reproduce the final three-attribute validation evaluation with:

```sh
.venv/bin/python -m avatar_diffusion.evaluate_conditioning \
  --checkpoint checkpoints/conditioning-pilot-face-pair-hair-step6000/face-pair-hair-step6000.pt \
  --manifest checkpoints/conditioning-pilot-face-pair-hair-step6000/manifest.json \
  --probe-manifest data/prepared/manifest.json \
  --validation-only --ordinary 32 \
  --color-edit distant --shape-edit distant \
  --output data/runs/reproduced-three-attribute-pilot
```

The attribute judge used by the evaluator is saved at `checkpoints/conditional-full-32x32-step5000/attribute-probe.pt`.
