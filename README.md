Deep Learning - Instructor: Vito Walter Anelli, Ph.D.  
M.D. in Computer Engineering - Politecnico di Bari  
Test code: 2026 VI - Released on September 21st, 2026  
Deadline: October 22nd, 2026

# I Tiny Text-Conditioned Avatar Diffusion from Scratch

## 1 Task Overview

In this assignment, you will build a small text-conditioned diffusion model that generates cartoon avatars from short structured descriptions. The goal is not to call a ready-made text-to-image system: you must implement and train the main model from scratch on a small image dataset.

The final result should be both technically inspectable and easy to demonstrate. A user should be able to enter a prompt such as “a blue cartoon avatar with round eyes and exaggerated proportions”, choose a seed, and inspect the generated 32x32 or 64x64 image.

Figure 1: Illustrative target space for the assignment: a small set of cartoon avatars with different text-controllable attributes such as hair, eyes, accessories, proportions, and color accents.

The research question is:

> Can a very small diffusion model, whose denoiser and text encoder are both trained from scratch, generalize to combinations of avatar attributes that were not observed together during training?

## 2 Objective

The main goal is to design, implement, train, and evaluate a complete pixel-space DDPM pipeline. Your solution must include:

### Sub-Objectives

- a reproducible image and caption preprocessing pipeline;
- a text tokenizer and text encoder trained from scratch;
- a compact U-Net denoiser trained from scratch;
- a text-conditioning mechanism;
- a noise schedule, forward noising process, reverse sampling loop, and checkpointing;
- evaluation on both ordinary and compositional out-of-distribution prompts.

## 3 Dataset

The recommended dataset is the Google Cartoon Set, which contains labelled 2D cartoon avatars in 10k and 100k versions. See the official page: Google Cartoon Set.

The dataset attributes should be converted into deterministic, multi-attribute captions. For example:

> “a boy with blue colors, round eyes, and exaggerated proportions”

The caption vocabulary and tokenizer must be derived from the training split only. A 10k subset is an acceptable fallback; the 100k version is recommended for the extended configuration.

## 4 Data Preprocessing

All preprocessing steps should be clearly documented and justified in your report. Resize the avatars to the selected resolution, normalize the image values consistently, and generate deterministic multi-attribute captions from the dataset metadata. The tokenizer vocabulary must be constructed from the training split only.

Do not use validation or test captions, normalization statistics, or attribute frequencies when constructing the training representation. Save the split definition and preprocessing configuration so that the complete pipeline can be reproduced.

### Compositional Split

The main split must be defined over attribute combinations rather than only over individual images. Hold out a controlled set of combinations, for example a particular color–artwork or color–proportion combination, and ensure that the corresponding combination is absent from training.

You must report:

- which individual attributes appear in training;
- which combinations are held out;
- the number of train, validation, ordinary test, and compositional-OOD examples;
- how the caption vocabulary is constructed without using validation or test text.

### Mandatory From-Scratch Constraints

The following components are forbidden in the main solution:

- Stable Diffusion, Tiny-SD, SDXL, Flux, or any other pretrained diffusion checkpoint;
- CLIP, T5, BERT, or any pretrained text encoder used for conditioning;
- a pretrained VAE or latent diffusion pipeline;
- a ready-made Diffusers training pipeline used as a black box;
- pretrained image or text embeddings as the main representation.

You may use PyTorch and ordinary tensor/optimization utilities. Standard layers such as convolutions, normalization, embeddings, and attention are allowed, but the U-Net forward pass, text encoder, conditioning path, diffusion objective, noise schedule, and reverse sampling loop must be implemented and documented by you.

## 5 Model Architecture

The recommended minimum model is a pixel-space DDPM with a compact U-Net. A reasonable envelope is:

- base channels: 64-128;
- two or three spatial resolutions;
- residual blocks with time embeddings;
- a 2-4 layer Transformer text encoder trained from scratch;
- text hidden size: 64-128;
- conditioning injected through cross-attention or other techniques.

## 6 Hints

You can:

- begin with a 32x32 smoke test and verify that the model can overfit a very small subset before scaling up;
- cache the deterministic captions, vocabulary, and split assignments to make every experiment reproducible;
- inspect generations across several seeds rather than selecting only the most attractive sample;
- keep the ablations small and focused so that the T4 budget is spent on analysis rather than on a broad hyperparameter sweep.

## 7 Training and Evaluation

Train the model by sampling a timestep, adding noise to a clean image, and predicting the corresponding noise target or velocity target. Use a fixed random seed for the main run and save enough information to resume training.

The minimum required experiments are:

- unconditional neural baseline;
- conditional model with the selected conditioning mechanism;

Do not spend the budget on a broad hyperparameter sweep. A small number of justified experiments and a strong analysis are preferred.

**Mandatory metrics:** Your evaluation must include both quality and conditioning metrics:

- image quality metric such as FID or KID, with all implementation details documented;
- diversity across seeds for the same prompt;
- parameter count, sampling time, and memory usage.

## 8 Deliverables

- A well-commented Python code implementation of the data preprocessing and model tuning pipeline.
- A report documenting the detailed approach, including data preprocessing, the model training, and evaluation results.
- Analysis and discussion of the model’s performance, challenges faced, and recommendations for improvement.
- A presentation that will be discussed at the time of the Oral Exam.

## Notes

You are encouraged to utilize existing deep learning libraries such as TensorFlow or PyTorch for implementing the model. Make sure to properly document your code and provide clear explanations in the report to demonstrate your understanding of the concepts and techniques used.

## Implementation

The project is being built incrementally. One preparation command creates the reproducible split manifest and training-only vocabulary. [Data preparation](docs/data.md) documents the dataset and image transform; [captions and tokenizer](docs/text.md) documents the text representation. The [unconditional DDPM](docs/unconditional.md) implements noise prediction and reverse sampling and includes a four-image overfit check. [Full-split training](docs/training.md) adds lazy loading, fixed validation, periodic samples, and exact epoch continuation.

The [64×64 pipeline check](docs/resolution-64x64.md) resizes source images directly and preserves the split and vocabulary. Training, checkpoint inference and evaluation support both resolutions. The [controlled width-64 experiment](docs/resolution-capacity-64x64.md) improves four-target reconstruction from 0/64 to 25/64 accepted matches at 8,000 updates. Continuing to 12,000 updates reduces this to 16/64; both final checkpoints fail the fixed overfit gate. A subsequent [128-image exploratory pilot](docs/resolution-128-pilot-64x64.md) lowers noise MSE on a shared 32-image validation subset. Continuing it to 4,000 updates reduces validation MSE by another 23% and produces a small caption-sensitivity signal, but images remain poor and semantic control is unverified. The [single-attribute prompt diagnostic](docs/prompt-edits-64x64.md) also finds very weak color/shape responsiveness. The [text-path inspection](docs/conditioning-path-64x64.md) confirms connected gradients and prompt-sensitive attention, but does not identify a unique cause of poor semantic control. The [complete reverse-chain trace](docs/reverse-chain-64x64.md) preserves all previous final samples and shows weak attribute response throughout generation. The [matched multiscale FiLM experiment](docs/conditioning-film-64x64.md) slightly lowers validation MSE at the same 4,000-update budget, but its complete paired samples show no useful improvement in image quality or semantic control. A subsequent [unconditional control](docs/unconditional-control-64x64.md) retains poor generation across sixteen distinct seeds on the same data and budget, supporting investigation of the base generation process. The [single-image unconditional diagnostic](docs/single-image-overfit-64x64.md) then fails its fixed reconstruction gate (0/16): low-noise direct reconstructions are accurate, but high-noise reconstructions and complete native chains remain poor. An [independent sampler verification](docs/sampler-oracle-64x64.md) subsequently passes coefficient and complete-trajectory checks with an ideal denoiser; the trained model still fails reconstruction. A [matched lower-learning-rate check](docs/single-image-learning-rate-64x64.md) reduces final pixel reconstruction error but still fails the single-image gate (0/16). A [bounded continuation to 8,000 updates](docs/single-image-continuation-64x64.md) produces more recognizable samples and further reduces pixel error, but still accepts 0/16 reconstructions. The [initial full-split 64×64 experiment](docs/full-split-64x64.md) is complete at 1,000 updates on all 7,757 training images (2.06 epochs). Quality and text control remain weak: ordinary/OOD KID are 0.4709/0.4744. One ordinary full caption exceeds the saved 79-token capacity; the supported-prompt evaluation and this coverage limitation are documented. The single-image reconstruction gate does not block full-data experiments. The [text-capacity correction](docs/text.md) now prepares new full-caption vocabularies with 82 positions; all 10,000 captions encode successfully, while archived checkpoints retain their original limits.

The [full-data run with schema-derived text capacity](docs/full-split-schema82-64x64.md) completes 2,000 updates from scratch (4.12 epochs). Validation MSE decreases from 0.02174 at step 1,000 to 0.01776 at step 2,000. Samples remain distorted and prompt control weak; every fixed sample is retained. No new test/OOD quality score is claimed for this checkpoint.

The [exact continuation to 5,000 updates](docs/full-split-schema82-continuation-64x64.md) reaches 10.31 epochs with unchanged settings. Validation MSE falls to 0.01198 and cycling captions raises MSE by 18.3%, compared with 0.28% at step 2,000. Final faces are more defined, but distorted samples and weak isolated face-shape control remain. All fixed prompt/seed comparisons are retained. The [completed ordinary/OOD quality evaluation](docs/quality-schema82-64x64.md) reports KID 0.2138/0.2198 on 256 samples per split and diversity on 16 prompts × 8 seeds. Under the matched selection protocol, these KID values are higher than the historical 32×32 values (0.1717/0.1781); different model sizes, exposure and reference resolution prevent an isolated resolution comparison. Semantic accuracy remains unverified.

The [saved unconditional baseline](checkpoints/unconditional-32x32-step5000/README.md) includes the trained 5,000-step checkpoint, metrics, samples, and instructions for inference or continuation.

The [text-conditioned DDPM](docs/conditional.md) adds a Transformer trained from scratch, cross-attention, prompt-and-seed inference, and a paired caption–image overfit check. The [saved conditional checkpoint](checkpoints/conditional-32x32-step8000/README.md) preserves the successful four-pair test.

[Conditional control evaluation](docs/conditioning-evaluation.md) checks ordinary and compositional prompts with paired fixed-seed text edits and an independently trained attribute judge.

The [multiscale conditioning pilot](docs/conditioning-intervention.md) compares a targeted U-Net text intervention against the attention-only conditional model before another full training run.

The [saved conditioning pilot](checkpoints/conditioning-pilot-face-pair-step5500/README.md) records the selected 5,500-step checkpoint, comparison checkpoints, validation metrics, and the decision to delay another full run until face-shape control improves.

The [two-shape overfit check](docs/shape-overfit.md) isolates face shape at a fixed face color before changing the full conditional model.

The [matched two-shape diagnostic](docs/shape-matched-overfit.md) balances hair group and color across the two forms. The earlier apparent shape response did not persist under this control; another full training run remains on hold.

The [factorial shape-and-hair test](docs/shape-hair-factorial.md) describes both visible attributes in the same four-image grid. Its exploratory 12,000-step continuation controls shape on the four seen training targets with hair and seed fixed; validation on a balanced subset is still needed.

The [saved factorial checkpoint](checkpoints/shape-hair-factorial-step12000/README.md) preserves both step-8,000 and step-12,000 models, paired evaluation metrics, and sample grids.

The [balanced three-attribute pilot](docs/conditioning-three-attribute-pilot.md) tests color and shape edits on validation prompts with hair held fixed before another full-split run.

The [saved three-attribute pilot](checkpoints/conditioning-pilot-face-pair-hair-step6000/README.md) preserves the 6,000-step model, validation-selected 5,500-step model, matched two-attribute reference, and paired validation results. The shape-control gate failed, so the full-split run remains on hold.

The [hair-balanced pilot](docs/conditioning-hair-balanced-pilot.md) preserves the same color×shape quotas and validation prompts while improving shape×hair coverage in the training subset. Its [saved checkpoint](checkpoints/conditioning-pilot-hair-balanced-step6000/README.md) fails the shape-edit gate. Quality and diversity evaluation and the command-line demo are complete. The remaining deliverables are the consolidated final report and oral presentation.

[Held-out quality and diversity evaluation](docs/quality-evaluation.md) reports KID for the full-split unconditional and conditional checkpoints on ordinary test images, conditional KID on compositional OOD images, and same-prompt variation across eight seeds. The [saved evaluation](checkpoints/conditional-quality-step5000/README.md) contains reproducible selections, metric JSON files, and visual grids.

[Validation shape evaluation](docs/shape-visual-validation.md) adds a fixed 14-pair visual baseline with training references and explicit ambiguous outcomes. A single AI review finds weak visible shape response; exact requested-shape judgments remain unresolved.

[Real-image scoring calibration](docs/shape-real-calibration.md) checks that reviewer on 21 label-hidden validation images. Its low coverage and accuracy do not support using the single-AI visual scores as a seven-class shape-correctness metric.

[The dual-attention pilot](docs/conditioning-dual-attention-pilot.md) adds cross-attention at 16×16 to the 8×8 model under a matched 3,000-update budget. Pixel sensitivity increases, but the validation shape-control gate fails; both checkpoints and all paired results are saved.

## Demo

Pass the prompt first and the seed second. The command generates one 32×32 PNG and prints its absolute path after saving it. Each run creates a new file under `data/runs/demo/`.

```sh
.venv/bin/python -m avatar_diffusion.demo \
  "a cartoon avatar with a round face, no facial hair, short curly hair." 42
```

The model was trained on structured English avatar descriptions. For prompts in the training format, see `checkpoints/conditional-full-32x32-step5000/sample-prompts.json`. Prompt control is limited; the evaluation is documented in [conditioning evaluation](docs/conditioning-evaluation.md).
