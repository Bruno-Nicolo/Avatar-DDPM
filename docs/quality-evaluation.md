# Held-out image quality and seed diversity

The assignment requires a distribution-quality metric and same-prompt diversity. This evaluation fixes the existing 5,000-step [unconditional](../checkpoints/unconditional-32x32-step5000/README.md) and [full-split conditional](../checkpoints/conditional-full-32x32-step5000/README.md) checkpoints. Neither model is selected or retrained using these results. The conditional checkpoint's weak prompt control is documented separately in [conditioning-evaluation.md](conditioning-evaluation.md).

## Protocol

[Kernel Inception Distance](https://arxiv.org/abs/1801.01401) is calculated by [torch-fidelity 0.4.0](https://torch-fidelity.readthedocs.io/en/latest/) using its `inception-v3-compat` features and default polynomial kernel. The Inception weights have SHA-256 `6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2`. These pretrained weights are used **only for evaluation**; the avatar denoiser and text encoder were trained from scratch.

Each KID calculation compares 256 generated 32×32 RGB PNGs with 256 real PNGs processed by the project's saved resize and normalization path, then converted to unsigned 8-bit RGB. It uses 50 seeded subsets of 100 images, with random seed 42. The reported standard deviation describes variation across those sampled subsets; it is not a confidence interval. KID is sensitive to the feature extractor and image preprocessing, so comparisons should use this exact protocol.

The ordinary test sample excludes the 32 source IDs used in earlier exploratory prompt evaluations. The OOD sample excludes the 16 inspected source IDs from each held-out color×shape pair and selects 128 remaining IDs per pair. Selection uses seed 42. Generated samples use seeds 100000–100255, one per source caption. The unconditional model uses the same test source IDs and seeds as the conditional model, without reading captions. Neither test nor OOD images were used to fit the models or select checkpoints.

```sh
TORCH_HOME=data/runs/torch-cache .venv/bin/python -m avatar_diffusion.evaluate_quality \
  --checkpoint checkpoints/conditional-full-32x32-step5000/checkpoint.pt \
  --split test --count 256 \
  --exclude-metrics checkpoints/conditional-full-32x32-step5000/conditioning-metrics.json \
  --output data/runs/conditional-quality-test

TORCH_HOME=data/runs/torch-cache .venv/bin/python -m avatar_diffusion.evaluate_quality \
  --checkpoint checkpoints/conditional-full-32x32-step5000/checkpoint.pt \
  --split compositional_ood --count 256 \
  --exclude-metrics checkpoints/conditional-full-32x32-step5000/conditioning-metrics.json \
  --output data/runs/conditional-quality-ood

TORCH_HOME=data/runs/torch-cache .venv/bin/python -m avatar_diffusion.evaluate_quality \
  --checkpoint checkpoints/unconditional-32x32-step5000/checkpoint.pt \
  --split test --count 256 \
  --exclude-metrics checkpoints/conditional-full-32x32-step5000/conditioning-metrics.json \
  --output data/runs/unconditional-quality-test
```

The commands preserve the generated and real PNGs under ignored `data/runs/` and reuse them on an identical rerun. Thus `generated_images_this_run` and `preparation_seconds` in the saved JSON describe the current invocation, not the original generation cost. Earlier checkpoint evaluations report sampling latency separately.

## Results

| Checkpoint | Reference split | KID mean | Subset standard deviation |
| --- | --- | ---: | ---: |
| Unconditional, 5,000 steps | Ordinary test | 0.17924 | 0.01202 |
| Conditional, 5,000 steps | Ordinary test | 0.17167 | 0.01155 |
| Conditional, 5,000 steps | Compositional OOD | 0.17805 | 0.00984 |

Lower KID is better under the same reference set and feature extractor. The conditional model's ordinary-test value is slightly lower than the unconditional baseline, but the difference is small relative to subset variation. The OOD reference distribution differs from the ordinary one, so the two conditional values do not isolate compositional generalization. KID measures image-distribution similarity, not whether generated attributes obey their captions.

For diversity, the first 16 fresh ordinary-test prompts from the quality selection were each sampled with seeds 0–7. The mean within-prompt pairwise pixel RMSE is **0.11235** on RGB values in `[0,1]`; the minimum individual pair is **0.07461**. The saved contact sheet shows substantial seed variation, alongside repeated face and hair patterns across different prompts. This supports a distinction between stochastic diversity and text control.

```sh
.venv/bin/python -m avatar_diffusion.evaluate_diversity \
  --selection data/runs/conditional-quality-test/selection.json \
  --output data/runs/conditional-diversity
```

The [saved quality-evaluation artifact](../checkpoints/conditional-quality-step5000/README.md) contains the selected IDs, scores, and diversity grid. The [command-line prompt-and-seed demo](../README.md#demo) uses the evaluated full-split conditional checkpoint. The consolidated final report and oral presentation remain to be prepared.

The subsequent [64×64 schema82 evaluation](quality-schema82-64x64.md) uses the exact conditional source IDs and seeds from this historical benchmark. It documents new results and the differences in model size, training exposure and reference resolution.
