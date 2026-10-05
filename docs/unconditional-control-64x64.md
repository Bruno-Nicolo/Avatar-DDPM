# Unconditional generation control at 64×64

This control removes the text-learning task from the 128-image pilot before another conditioning change or full-split run. It trains the existing unconditional U-Net from scratch, then compares every fixed generated sample with the archived attention-only and multiscale-FiLM models.

## Fixed protocol

Use the same 128 training and 32 validation IDs and direct 64×64 preprocessing, width 64, seed 42, batch four, AdamW 2e-4, 100 diffusion steps and exactly 4,000 updates (16,000 examples, 125 epochs). Common U-Net initial weights are tensor-identical to a freshly initialized conditional model at seed 42. Removing the text encoder and cross-attention changes parameter count from 1,286,915 to 1,123,203. This is a simpler learning-task control; it does not isolate a parameter-count-independent conditioning effect. Unlike zero-initialized FiLM, removing attention does not preserve the conditional model's initial output.

The protocol records conditional checkpoint hashes and sample selection before training. At final evaluation, require identical training settings, source IDs, consumed batch sizes, sampler cursor and training-noise generator state. Conditional fingerprints hash PNGs and caption CSVs; unconditional fingerprints hash PNGs only. Verify each against its own checkpoint rather than comparing these different hash definitions directly.

Use sixteen unique seeds, 0–15, for each model. The conditional prompts are the existing first eight sorted training and eight validation prompts, assigned one seed each in that order. Generate all 48 samples with the production sampler and preserve all four comparison grids. These expand the earlier pilot's seed-0/1 views without replacing its archived samples or selecting favorable outputs. The unconditional sample has no requested source-image target: the source column identifies the conditional prompt and is only a visual reference for the unconditional output.

Compute fixed-corruption noise MSE on all 128 training and 32 validation images with seed 10042 and batch size 16 for each model. These losses describe denoising, not image quality. No attribute judge, semantic accuracy, KID, test/OOD pixels or automatic extension is used.

## Results

All three checkpoints end at 4,000 updates and 16,000 examples with sampler epoch 125, cursor zero. Their consumed batch histories, source IDs and final training-noise generator states match. The unconditional run uses 847.50 seconds of training and peaks at 492.05 MiB. Local timings are descriptive, not a controlled hardware speed benchmark.

| Model | Parameters | Train fixed-corruption noise MSE | Validation fixed-corruption noise MSE |
| --- | ---: | ---: | ---: |
| Unconditional | 1,123,203 | 0.01636287 | 0.02105469 |
| Conditional attention | 1,286,915 | 0.01608600 | 0.02063681 |
| Conditional FiLM | 1,328,515 | 0.01627850 | 0.02033278 |

The unconditional validation loss is about 2.0% higher than attention and 3.6% higher than FiLM. Its best intermediate validation loss was 0.01983375 at 3,500 updates; this checkpoint is not substituted for the predeclared 4,000-update endpoint. Initial unconditional validation MSE was 1.038294, compared with 1.040819 for the conditional models.

Inspection of all four comparison grids finds poor generation quality in every model. Across sixteen distinct seeds, samples contain irregular, noisy face-like structures, inconsistent contours and large color patches. Some samples show recognizable eyes or hair-like regions, but the outputs do not resemble the clean source avatars. The unconditional outputs share many coarse structures with the conditional outputs at the same seed; removing the text task does not produce a clear qualitative quality improvement in these fixed samples. There is no predefined numeric image-quality threshold or semantic accuracy measurement, so no acceptance percentage is assigned.

## Interpretation and next step

The poor generation persists under the simpler unconditional task with the same data, common U-Net initialization and training budget. This supports investigating the base generation process before adding further text-conditioning mechanisms. It does not identify a unique defect in the U-Net, objective, schedule or sampler, and it does not prove that a longer or larger run could never work. Parameter counts and initial outputs differ, so the experiment is not an isolated test of text-conditioning cost.

Keep this final checkpoint and the complete negative comparison. Do not extend the run or start full-split training automatically. A focused next diagnostic is unconditional overfitting of one fixed 64×64 training image: compare direct-corruption reconstructions with complete native reverse-chain samples under a fixed update budget and all predefined seeds. Removing multimodal target ambiguity would make an end-to-end reconstruction failure easier to inspect. The [single-image diagnostic](single-image-overfit-64x64.md) has now completed at 2,000 updates and fails the fixed gate (0/16). It preserves good low-noise direct reconstructions but poor high-noise and native-chain behavior. Its different batch size and budget prevent treating it as a matched causal comparison; the earlier four-target conditional experiments remain separate evidence.

## Verification and artifacts

The 49-test suite passes. Source fingerprints match each model's own data contract. Every saved sample is finite, bounded in [-1, 1] and has the declared dimensions. Train/validation unconditional denoising metrics repeat exactly. Two unconditional samples and one sample from each conditional checkpoint reproduce tensor-exactly. All four comparison grids regenerate byte-exactly. Matching guards reject deliberately altered shared protocol fields. Complete artifact checksums and prior control-artifact checksums pass.

The [artifact](../checkpoints/unconditional-64x64-128-step4000/README.md) preserves the prospective protocol, training state, all 48 samples, metrics, verification and all comparison grids.

![All seeds zero through three](../checkpoints/unconditional-64x64-128-step4000/comparison-seeds-00-03.png)
![All seeds four through seven](../checkpoints/unconditional-64x64-128-step4000/comparison-seeds-04-07.png)
![All seeds eight through eleven](../checkpoints/unconditional-64x64-128-step4000/comparison-seeds-08-11.png)
![All seeds twelve through fifteen](../checkpoints/unconditional-64x64-128-step4000/comparison-seeds-12-15.png)
