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

The demo explicitly uses
`checkpoints/conditional-semantic-5000-32x32/checkpoint.pt`, selected by the user
for stronger prompt conditioning at the cost of image quality. It is a GELU
model trained on5,000 selected images, with129 tokens and82-token capacity.

On matched complete descriptions it reaches83.6% face-shape accuracy and79.7%
hair-length accuracy, versus26.6% and56.3% for the previous demo. All six
requested attributes exceed70% on that panel. Paired512 full-panel KID worsens
**0.01074 → 0.02563** (lower is better), within the declared+0.02 tolerance.
Short requests remain unreliable: joint three-attribute success improves
10.2%→31.3%, but hair length and several other attributes stay below70%.
Classifier limitations and pending human review are recorded in the reports.

Each invocation saves a new PNG under `data/runs/demo/`, without rewriting the
prompt. See [complete demo prompts](docs/demo-prompts.md), the
[selected checkpoint evidence](checkpoints/conditional-semantic-5000-32x32/README.md),
and the [short-request evaluation](docs/short-practical-conditioning-70.md).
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

```sh
.venv/bin/python -m unittest discover -s tests
```

The subsequent [generic-caption pilot](docs/generic-caption-conditioning.md)
improves short-prompt hair control and matched KID, with complete-caption
shape/beard tradeoffs. Its [checkpoints and evidence](checkpoints/generic-caption-conditioning-pilot/README.md)
remain separate from the explicit demo selection.
