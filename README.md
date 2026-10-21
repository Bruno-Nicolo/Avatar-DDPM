# Tiny Text-Conditioned Avatar Diffusion

Deep Learning exam project, Politecnico di Bari. A pixel-space DDPM generates
32×32 cartoon avatars from English descriptions. The U-Net and Transformer text
encoder are trained from scratch. See the [assignment](docs/assignment.md).

## Code

Read the pipeline in this order:

1. `avatar_diffusion/data.py`, `captions.py`, `dataset.py`: images, deterministic captions, training-only vocabulary and compositional splits.
2. `avatar_diffusion/text_encoder.py`: two Transformer layers with GELU and attention masks.
3. `avatar_diffusion/conditional_unet.py` and `ddpm.py`: text cross-attention, residual U-Net, forward noising, MSE objective and reverse sampling.
4. `avatar_diffusion/train.py`: dataset loaders, model and optimizer setup, exact resume, training updates and fixed validation.
5. `avatar_diffusion/evaluate_quality.py` and `evaluate_conditioning.py`: KID, attribute control, diversity and runtime measurements.

New training uses **GELU**, attention uses **Softmax**, the DDPM loss is **MSE**,
and the independent attribute judge uses **Cross Entropy**. These functions
appear in the supplied course notes. The final noise prediction has no activation.
[Architecture and refactoring notes](docs/course-model.md) explain the tensor
shapes and the distinction between the new model and the evaluated reference.

## Training

```sh
.venv/bin/python -m avatar_diffusion.prepare_data
.venv/bin/python -m avatar_diffusion.train --conditional \
  --training-selection experiments/results/stratified-1024-selection.json \
  --validation-images 128 --batch-size 16 --steps 32000 \
  --eval-every 2000 --checkpoint-every 2000 --log-every 500 --samples 4 \
  --device cpu --output data/runs/course-gelu-1024-32000
```

Omit `--conditional` for a new unconditional GELU baseline. Use a separate output
directory for every run. The [training guide](docs/training.md) documents the
update budget and exact continuation checks. Source and data provenance must
match when resuming. Existing SiLU weights cannot resume a GELU run.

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
The original SiLU reference remains available for historical comparisons.

## Evaluation and historical evidence

New sampling and evaluation commands require a GELU checkpoint. Use `--reference`
explicitly when evaluating an original SiLU model; add `--reference-probe`
when also using its original SiLU judge. Model and judge selections are independent
so a comparison can evaluate both generators with the same validated GELU judge. A new
GELU judge must be trained and validated before reporting its attribute metrics;
its scores cannot silently replace scores from the old judge.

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
