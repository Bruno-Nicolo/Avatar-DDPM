# U-Net capacity at 64×64

Increasing the denoiser's base channels from 32 to 64 improves accepted four-target reconstructions at 64×64 from 0/64 to 25/64 after 8,000 updates. The fixed overfit gate still fails. A bounded continuation to 12,000 updates then reduces accepted reconstructions to 16/64. Neither final checkpoint passes the gate, so full-split training remains on hold. The noise-MSE objective, sampler, captions and dataset resolution were unchanged.

## Fixed protocol

Train from scratch on the same four source images and captions, with the same four validation IDs, vocabulary, seed 42, batch size 4, learning rate 2e-4, AdamW settings, 100-step scaled-linear schedule, three spatial levels, two-layer text encoder and quarter-resolution cross-attention. Change only `base_channels` from 32 to 64. Training lasts 8,000 updates (32,000 examples seen). The 64×64 control checkpoint and metrics are fixed by SHA-256 in the artifact protocol.

Both models use the same independently seeded training noise generator and epoch ordering at the same image resolution. The larger network consumes a different number of initialization draws, so equal seeds do not imply equal initial text-encoder weights. The intervention changes the width of the U-Net, time embeddings and image-side attention together, as defined by the existing architecture. The tokenizer and text-encoder dimensions stay fixed. An equal update budget is not an equal computation budget.

Evaluate only the final checkpoint, all four prompts and seeds 0–15. The unchanged gate requires at least 48/64 accepted requested-target matches and at least 8/16 per prompt. Acceptance requires both the requested nearest target and distance inside the target's conservative foreground matching radius. Do not substitute the best-validation checkpoint or select seeds after seeing results. No attribute probe, test/OOD pixels, KID or loss optimization is used in this diagnostic.

```sh
.venv/bin/python -m avatar_diffusion.train \
  --conditional --manifest data/prepared/64x64/manifest.json \
  --vocab data/prepared/64x64/vocab.json \
  --images 4 --validation-images 4 --steps 8000 --batch-size 4 \
  --base-channels 64 --timesteps 100 --samples 2 \
  --device cpu --threads 4 --log-every 100 \
  --eval-every 500 --checkpoint-every 500 \
  --output data/runs/64x64/conditional-width64-step8000
```

The run configuration was checked before final sampling: the sole differing configuration field is `base_channels`. Evaluation also verified source IDs, captions, fixed control hashes, all 8,000 batch sizes, sampler cursor and the final state of the independently seeded training-noise generator. All matched the control. Metrics and complete sample grids are preserved in the [width-64 artifact](../checkpoints/conditional-64x64-width64-step8000/README.md).

The protocol permitted a larger validation pilot only after passing the reconstruction gate. It did not permit a generalization claim from memorizing four pairs. No full-split training was performed.

## Results

| Metric at 8,000 updates, 64×64 | Base width 32 | Base width 64 |
| --- | ---: | ---: |
| Parameters | 413,635 | 1,286,915 |
| Accepted requested-target reconstructions | 0/64 | 25/64 |
| Accepted matches by prompt | 0, 0, 0, 0 | 5, 10, 5, 5 |
| Nearest-target prompt matches | 39/64 | 60/64 |
| Correct-caption training-target noise MSE | 0.006503 | 0.003324 |
| Cycled-caption training-target noise MSE | 0.015329 | 0.023371 |
| Cycled/correct noise-MSE ratio | 2.357 | 7.030 |
| Final four-image validation noise MSE | 0.003874 | 0.004672 |
| Training/data seconds on CPU | 932.94 | 1,920.15 |
| Process peak RSS, MiB | 429.94 | 563.67 |
| Sampling seconds for all 64 images | 43.74 | 98.85 |

The intervention reaches 39.06% accepted reconstruction and 93.75% nearest-target accuracy. Three prompts remain below the per-prompt minimum of eight accepted samples; the total remains below 48. The gate is unchanged and fails. The loss-based conditioning diagnostic improves substantially on the four training targets. It is not a conditioning score on unseen examples.

The complete grids show clearer colors, recognizable hair and glasses and cleaner backgrounds than the width-32 control. Several seeds still produce stretched faces, displaced features or overlapping contours. These visual observations are consistent with partial reconstruction improvement; they do not override the fixed distance gate. All seeds are shown, not a curated sample selection.

Final validation loss is worse even though training-target reconstructions improve. These are four different validation images, not the four reconstruction targets. This diagnostic therefore provides no basis for choosing the main model by validation noise MSE alone or claiming improved generalization. The best-validation checkpoint was not substituted for the final checkpoint.

Increasing width gives 3.11× as many parameters. Recorded training/data time rises by about 2.06× and sampling time by about 2.26× on CPU. These are measured run costs, not a controlled hardware benchmark; the control includes an earlier resumed segment and system load can vary. The sole seed and four-image subset also limit conclusions about the size of the capacity effect.

## Bounded continuation to 12,000 updates

The width-64 checkpoint was continued for exactly 4,000 additional updates, keeping its configuration, four targets, captions, optimizer, noise schedule and sampler unchanged. The endpoint and gate were recorded before training in the [continuation artifact](../checkpoints/conditional-64x64-width64-step12000/README.md). Only the final checkpoint was evaluated on all four prompts and seeds 0–15; the best-validation state was not substituted.

| Width 64 at 64×64 | 8,000 updates | 12,000 updates |
| --- | ---: | ---: |
| Examples seen | 32,000 | 48,000 |
| Accepted requested-target reconstructions | 25/64 | 16/64 |
| Accepted matches by prompt | 5, 10, 5, 5 | 2, 2, 1, 11 |
| Nearest-target prompt matches | 60/64 | 58/64 |
| Correct-caption training-target noise MSE | 0.003324 | 0.002117 |
| Cycled-caption training-target noise MSE | 0.023371 | 0.027692 |
| Cycled/correct noise-MSE ratio | 7.030 | 13.083 |
| Final four-image validation noise MSE | 0.004672 | 0.004419 |
| Cumulative training/data seconds on CPU | 1,920.15 | 2,876.16 |
| Process peak RSS, MiB | 563.67 | 578.39 |
| Sampling seconds for all 64 images | 98.85 | 103.00 |

The continuation costs another 956.01 seconds (about 16 minutes) of training/data time. Parameters remain 1,286,915. The fixed gate fails: 16 accepted matches are below 48, and three prompts remain below eight. The last prompt improves from five to eleven accepted matches while the others regress. Nearest-target accuracy also decreases. This is not a uniform improvement obscured by an aggregate score.

Known-target noise prediction improves and the caption-loss ratio increases, while the reverse-chain reconstruction gate gets worse. Lower noise MSE therefore does not establish better final samples in this experiment. The grids retain broad prompt identity, but several seeds show blurred or displaced faces and overlapping features. These are aligned-pixel reconstruction results on four training pairs, not a perceptual quality benchmark or a generalization test.

The predeclared endpoint has been reached; no extension beyond 12,000 updates was performed. More updates alone did not resolve the failed overfit gate in this run. One seed, four targets and two evaluated endpoints do not establish that further optimization could never help.

The next small step should compare teacher-forced denoising at 8,000 and 12,000 updates across fixed noise levels and contrast it with the corresponding reverse-chain reconstructions. That can localize where the loss/reconstruction discrepancy appears before choosing another intervention. A sampler error, background-dominated objective or insufficient spatial context remains a hypothesis, not a demonstrated cause. Full-split training remains on hold.

![All seeds 0–3, 8k and 12k](../checkpoints/conditional-64x64-width64-step12000/comparison-seeds-00-03.png)

Continuation verification: configuration, source IDs, the first 8,000 history entries and batch sizes are preserved. Replaying the additional training-noise draws reaches the exact final generator state. The sampler reaches epoch 12,000 with 48,000 examples; archived manifest and vocabulary match the checkpoint. All 64 decisions were recalculated from saved tensors and confirm 2, 2, 1, 11 accepted matches. Seed-zero inference is tensor-identical. All four comparison sheets reproduce byte-identically, and the continuation artifact checksums pass.

## Original 8,000-update comparison

![Fixed seeds 0–3, control and intervention](../checkpoints/conditional-64x64-width64-step8000/comparison-seeds-00-03.png)


Verification: the final sampler reaches epoch 8,000 with 32,000 examples; manifest and vocabulary match the checkpoint. All 64 reconstruction decisions were recalculated from the saved tensors and confirm accepted counts 5, 10, 5, 5. Seed-zero inference reproduces its saved tensor exactly. All four control/intervention comparison sheets reproduce byte-identically, all 21 artifact checksums pass, and `git diff --check` is clean. The gate helper was also checked to reject duplicate pairs and matches to the wrong requested target.


The user subsequently authorized a [128-image exploratory pilot](resolution-128-pilot-64x64.md), alongside the fixed-corruption diagnosis. It uses a new balanced subset and a bounded 2,000-update budget; it does not relax or pass the failed four-target gate. On its shared 32-image validation subset the denoising error improves, but caption sensitivity remains negligible and final samples remain poor.
