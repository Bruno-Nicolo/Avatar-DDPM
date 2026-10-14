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

The [saved unconditional baseline](checkpoints/unconditional-32x32-step5000/README.md) includes the trained 5,000-step checkpoint, metrics, samples, and instructions for inference or continuation.

The [text-conditioned DDPM](docs/conditional.md) adds a Transformer trained from scratch, cross-attention, prompt-and-seed inference, and a paired caption–image overfit check. The [saved conditional checkpoint](checkpoints/conditional-32x32-step8000/README.md) preserves the successful four-pair test.

[Conditional control evaluation](docs/conditioning-evaluation.md) checks ordinary and compositional prompts with paired fixed-seed text edits and an independently trained attribute judge.

The [model improvement plan](docs/model-improvement-plan.md) defines staged experiments for image quality and prompt fidelity, with evaluation gates before scaling training.

The next training dataset uses a frozen [1,024-image train selection](experiments/results/stratified-1024-selection.json),
including the previous 512 images and covering all 75 observed color/shape pairs.
See [selection checks and usage](experiments/README.md#current-training-selection-1024-images).
The [completed 8k training](checkpoints/conditional-stratified-1024-32x32-step8000/README.md)
does not improve color/shape edit success over the 512/8k pilot and fails the
existing semantic/quality demo gates. Its checkpoint is preserved; the demo
retains the verified quality/control choice below.

[Focused improvement experiments](experiments/README.md) record controlled pilots. [Longer training](checkpoints/conditional-pilot-128-32x32-step8000/README.md) improves validation KID and color control without new layers, but still fails the complete conditioning gate. This was the previous demo checkpoint; the current choice is documented below. [Quality evaluation](docs/quality-evaluation.md) documents the metric and its uncertainty.

## Demo

The demo uses the conditional 32×32 checkpoint with **corrected hair/facial-hair descriptions**, trained from scratch on **1,024 images for 32,000 updates (500 epochs)**, with an 82-token prompt capacity. Matched validation KID is **0.01126**, versus 0.01473 for the previous corrected512 demo; the paired full-panel comparison establishes quality improvement on this panel. Color-edit success is **76.56%**, versus 74.22%, with inconclusive improvement confidence. The user explicitly selected this checkpoint despite failed short-prompt and preservation acceptance criteria; those historical results remain unchanged. Pass the prompt first and the seed second:

```sh
.venv/bin/python -m avatar_diffusion.demo \
  "a cartoon avatar with a round face, no facial hair, short curly hair." 42
```

Each run saves a new 32×32 PNG under `data/runs/demo/` and prints its absolute path. The model was trained on structured English descriptions; see `checkpoints/conditional-corrected-labels-1024-32x32-step32000/sample-prompts.json` for saved examples. Independent attribute control remains unreliable; see the [checkpoint evaluation](checkpoints/conditional-corrected-labels-1024-32x32-step32000/README.md). Keep the demo on the best evaluated checkpoint as new experiments are completed; an experiment's recency alone does not establish improvement.

On macOS, `demo.sh` runs the demo and opens the generated PNG in Preview.
Both the quoted prompt and the seed are required. The script also works
when invoked by absolute path from another directory:

```sh
./demo.sh "a cartoon avatar with a round face, no facial hair, short curly hair." 42
```

Short descriptions can still miss requested hair and facial hair. The [reported prompt regression](experiments/results/demo-prompt-regression/README.md) reproduces the exact seed-42 request and documents the limits of the current evaluation. The quality/color gains above do not establish improved adherence for every prompt.

[Four complete prompts](docs/demo-prompts.md) provide copyable commands and controlled beard/hair comparisons, all checked against the selected checkpoint vocabulary.

### Earlier experiment decisions

The following decisions describe the original experiments against the former 128-image / 8k demo. The current 512-image / 32k selection is an explicit user decision and does not change those results.

The [CFG pilot](checkpoints/conditional-cfg-pilot-128-32x32-step8000/README.md) achieves lower validation KID (0.0628), but worsens independent edits and unedited color preservation. The full-caption checkpoint was retained at the time for its measured quality/control tradeoff.

The [512-image stratified candidate](checkpoints/conditional-stratified-512-32x32-step8000/README.md)
covers all 75 observed training color/shape pairs and improves correct color edits
from 12.5% to 29.7% at the same update budget. Its validation KID worsens to 0.1047
and the full conditioning gate fails, so it does not replace the demo checkpoint.

The [512-image continuation to 16k updates](checkpoints/conditional-stratified-512-32x32-step16000/README.md)
reduces validation KID to 0.03294 and improves original-prompt accuracy, with the
same architecture. It fails the prospective unedited-attribute preservation
gate, so it was not promoted at the time.

The [matched caption-order experiment](checkpoints/caption-order-512-32x32-step18000/README.md)
reduces sensitivity to clause order but worsens color control and KID, so it is
rejected. Its canonical 18k control improves KID to 0.02446, while failing the
then-current demo acceptance margins and was not promoted.

The [eight-target acquisition diagnostic](checkpoints/attribute-learning-8-32x32-step8000/README.md)
separates full-caption reconstruction from attribute control. Fixed-order training
reconstructs all original-order targets but fails color dependence and reordered
prompts. Mixed-order training improves reordered reconstruction but fails every
color/shape-dependence check. Neither network is promoted; inference prompts are
passed through unchanged.

The [dedicated decoder-attention pilot](checkpoints/decoder-attention-512-32x32-step18000/README.md)
adds independent 16×16 text attention with 1.53% more parameters. Its matched
16k-to-18k continuation fails semantic improvement and preservation confidence,
while quality and order stability remain similar. The branch is not adopted in
the production architecture or demo; its checkpoint and complete evidence are
preserved.


The [512-image / 32k experiment](checkpoints/conditional-stratified-512-32x32-step32000/README.md)
matches the previous demo's 1,000 mean exposures per training image. It improves KID to
0.01642 and color-edit success to 68.75%, but fails the original preservation and diversity
promotion criteria. The user subsequently selected it for the demo, prioritizing image
quality and color control. Attribute control is the next improvement priority.


A [training-caption audit](experiments/results/hair-label-audit/README.md) found
inconsistent hairstyle and facial-hair descriptions. These labels are corrected
for future training; the local training vocabulary has been regenerated. This
does not update the current demo's learned weights or resolve the reported
short-prompt issue yet. Quality comparisons now require identical actual prompt
text, so old scores must not be mixed with a corrected-caption panel.


The [corrected-caption 512-image / 32k run](checkpoints/conditional-corrected-labels-512-32x32-step32000/README.md)
completed training and matched-text evaluation. KID is 0.01473 versus the
reevaluated demo's 0.01643; improvement is not established by the paired interval.
Color-edit success is 74.22% versus 69.53%, with inconclusive confidence bounds.
The exact reported short prompt and the short beard/hair review still fail.
At evaluation time the original-label 512/32k demo was retained; the user subsequently selected the corrected-label checkpoint explicitly.
