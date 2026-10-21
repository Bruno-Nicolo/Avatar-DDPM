# Tiny Text-Conditioned Avatar Diffusion

Deep Learning exam project, Politecnico di Bari. A pixel-space DDPM generates
32×32 cartoon avatars from English descriptions. The U-Net and Transformer text
encoder are trained from scratch. See the [assignment](docs/assignment.md).

## Code

Read the pipeline in this order:

1. `avatar_diffusion/data.py`, `captions.py`, `dataset.py`: images, deterministic captions, training-only vocabulary and compositional splits.
2. `avatar_diffusion/text_encoder.py`: two Transformer layers with GELU and attention masks.
3. `avatar_diffusion/conditional_unet.py` and `ddpm.py`: text cross-attention, residual U-Net, forward noising, MSE objective and reverse sampling.
4. `avatar_diffusion/train.py`: dataset loaders, model and optimizer setup, training updates, fixed validation and model export.
5. `avatar_diffusion/evaluate_quality.py` and `evaluate_conditioning.py`: KID, attribute control, diversity and runtime measurements.

New training uses **GELU**, attention uses **Softmax**, the DDPM loss is **MSE**,
and the independent attribute judge uses **Cross Entropy**. These functions
appear in the supplied course notes. The final noise prediction has no activation.
[Architecture and refactoring notes](docs/course-model.md) explain the tensor
shapes and the current model architecture.

## Training

First create the virtual environment, install the dependencies and download the
dataset following [data preparation](docs/data.md). From the repository root:

```sh
.venv/bin/python -m avatar_diffusion.prepare_data
.venv/bin/python -m avatar_diffusion.train --conditional \
  --images 128 --batch-size 16 --steps 1000 \
  --output data/runs/conditional-example
```

Omit `--conditional` for an unconditional baseline, or omit `--images` to use the
full train split. Use a new output directory for each run. The
[training guide](docs/training.md) lists the eight CLI arguments and fixed project
settings. Each run starts from scratch with seed 42; images always stay in RAM.
Checkpoints contain weights, model configuration, vocabulary and evaluation
metadata. Hashing and exact continuation are omitted for clarity.

`--attribute-teacher checkpoints/semantic-probes-full-train/teacher.pt` enables
the fixed semantic recipe: balanced sampling, practical captions and weighted
attribute losses. It requires `--conditional`. This command starts a new model;
it does not reproduce the selected demo's multi-phase training history.

## Evaluated demo

```sh
./demo.sh "a cartoon avatar with a round face, no facial hair, short curly hair." 42
```

The demo explicitly uses the user-selected GELU candidate at
`checkpoints/generic-caption-conditioning-pilot/candidate/checkpoint.pt`.
It uses 5,000 selected images, 129 tokens and 82-token capacity. Generic
training captions and grouped Cross Entropy improve short-prompt control;
inference receives the exact supplied text.

On 24 new requests × four seeds, long-hair accuracy improves **34.4% → 84.4%**
and joint four-attribute accuracy **18.8% → 44.8%** over the previous semantic
demo. Matched 512-image full-panel KID improves **0.02563 → 0.02164** (lower is
better). Complete-caption face-shape accuracy falls **83.6% → 71.9%** and
facial-hair presence **96.9% → 92.2%**. Beard/glasses remain visually uncertain;
the original absolute automatic and visual acceptance failures are unchanged.
Human review remains pending. The user explicitly accepted this tradeoff.

Each invocation saves a new PNG under `data/runs/demo/`, without rewriting the
prompt. See [complete demo prompts](docs/demo-prompts.md), the
[selected checkpoint evidence](checkpoints/generic-caption-conditioning-pilot/README.md),
and the [generic-caption evaluation](docs/generic-caption-conditioning.md).

## Evaluation and historical evidence

Sampling and evaluation commands require a GELU checkpoint. The attribute judge
must also be trained and validated with GELU before reporting its metrics;
its scores cannot silently replace scores from historical judges.

[Quality evaluation](docs/quality-evaluation.md),
[conditioning evaluation](docs/conditioning-evaluation.md),
[development history](docs/development-history.md) and
[experimental reports](experiments/README.md) preserve the measured results and
failed decisions. Frozen historical protocols refer to the sources at commit
`43e6995070623fc1f047941345a479920baae15a`; use that revision to reproduce those
experiments. Their source hashes and acceptance decisions remain unchanged.

The delivery omits the development test suite and experimental Python runners.
Their removal does not change the saved results or the selected demo checkpoint.
The final report's 156-test verification log is retained at
`report/evidence/final-evaluation/code-tests.log`. Tests and runners can be
recovered from the pre-cleanup revision
`90d0b2ad28bfcbb724009cc17781f7368c0b3b9a`; reproducing a particular experiment
still requires its declared sources and hashes. The final pilot also includes
its frozen tests and runners in
`checkpoints/generic-caption-conditioning-pilot/frozen-experiment.zip`.

Use the six scripts documented in [the report guide](report/README.md) to
reproduce the final evaluation, baseline, resource measurements and report assets.
Commands invoking `experiments.*` in development notes and checkpoint records
are historical and require the corresponding archived source environment.

The subsequent [generic-caption pilot](docs/generic-caption-conditioning.md)
improves short-prompt hair control and matched KID, with complete-caption
shape/beard tradeoffs. Its [checkpoints and evidence](checkpoints/generic-caption-conditioning-pilot/README.md)
include the candidate subsequently selected explicitly by the user for the demo.
