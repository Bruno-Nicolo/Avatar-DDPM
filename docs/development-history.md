# Development history before the course-style refactor

This is the original implementation narrative at commit `43e6995070623fc1f047941345a479920baae15a`. Historical commands and results describe the original architecture. The current user-selected GELU demo and its measured tradeoff are documented in the [current README](../README.md). Frozen experiments must be reproduced from that revision; their recorded source hashes have not been rewritten.

## Implementation

The project is being built incrementally. One preparation command creates the reproducible split manifest and training-only vocabulary. [Data preparation](../docs/data.md) documents the dataset and image transform; [captions and tokenizer](../docs/text.md) documents the text representation. The [unconditional DDPM](../docs/unconditional.md) implements noise prediction and reverse sampling and includes a four-image overfit check. [Full-split training](../docs/training.md) adds lazy loading, fixed validation, periodic samples, and exact epoch continuation.

The [saved unconditional baseline](../checkpoints/unconditional-32x32-step5000/README.md) includes the trained 5,000-step checkpoint, metrics, samples, and instructions for inference or continuation.

The [text-conditioned DDPM](../docs/conditional.md) adds a Transformer trained from scratch, cross-attention, prompt-and-seed inference, and a paired caption–image overfit check. The [saved conditional checkpoint](../checkpoints/conditional-32x32-step8000/README.md) preserves the successful four-pair test.

[Conditional control evaluation](../docs/conditioning-evaluation.md) checks ordinary and compositional prompts with paired fixed-seed text edits and an independently trained attribute judge.

The [model improvement plan](../docs/model-improvement-plan.md) defines staged experiments for image quality and prompt fidelity, with evaluation gates before scaling training.

The next training dataset uses a frozen [1,024-image train selection](../experiments/results/stratified-1024-selection.json),
including the previous 512 images and covering all 75 observed color/shape pairs.
See [selection checks and usage](../experiments/README.md#current-training-selection-1024-images).
The [completed 8k training](../checkpoints/conditional-stratified-1024-32x32-step8000/README.md)
does not improve color/shape edit success over the 512/8k pilot and fails the
existing semantic/quality demo gates. Its checkpoint is preserved; the demo
retains the verified quality/control choice below.

[Focused improvement experiments](../experiments/README.md) record controlled pilots. [Longer training](../checkpoints/conditional-pilot-128-32x32-step8000/README.md) improves validation KID and color control without new layers, but still fails the complete conditioning gate. This was the previous demo checkpoint; the current choice is documented below. [Quality evaluation](../docs/quality-evaluation.md) documents the metric and its uncertainty.

## Demo

The demo uses the conditional 32×32 checkpoint with **corrected hair/facial-hair descriptions**, trained from scratch on **1,024 images for 32,000 updates (500 epochs)**, with an 82-token prompt capacity. Matched validation KID is **0.01126**, versus 0.01473 for the previous corrected512 demo; the paired full-panel comparison establishes quality improvement on this panel. Color-edit success is **76.56%**, versus 74.22%, with inconclusive improvement confidence. The user explicitly selected this checkpoint despite failed short-prompt and preservation acceptance criteria; those historical results remain unchanged. Pass the prompt first and the seed second:

```sh
.venv/bin/python -m avatar_diffusion.demo \
  "a cartoon avatar with a round face, no facial hair, short curly hair." 42
```

Each run saves a new 32×32 PNG under `data/runs/demo/` and prints its absolute path. The model was trained on structured English descriptions; see `checkpoints/conditional-corrected-labels-1024-32x32-step32000/sample-prompts.json` for saved examples. Independent attribute control remains unreliable; see the [checkpoint evaluation](../checkpoints/conditional-corrected-labels-1024-32x32-step32000/README.md). Keep the demo on the best evaluated checkpoint as new experiments are completed; an experiment's recency alone does not establish improvement.

On macOS, `demo.sh` runs the demo and opens the generated PNG in Preview.
Both the quoted prompt and the seed are required. The script also works
when invoked by absolute path from another directory:

```sh
./demo.sh "a cartoon avatar with a round face, no facial hair, short curly hair." 42
```

Short descriptions can still miss requested hair and facial hair. The [reported prompt regression](../experiments/results/demo-prompt-regression/README.md) reproduces the exact seed-42 request and documents the limits of the current evaluation. The quality/color gains above do not establish improved adherence for every prompt.

[Four complete prompts](../docs/demo-prompts.md) provide copyable commands and controlled beard/hair comparisons, all checked against the selected checkpoint vocabulary.

### Earlier experiment decisions

The following decisions describe the original experiments against the former 128-image / 8k demo. The current 512-image / 32k selection is an explicit user decision and does not change those results.

The [CFG pilot](../checkpoints/conditional-cfg-pilot-128-32x32-step8000/README.md) achieves lower validation KID (0.0628), but worsens independent edits and unedited color preservation. The full-caption checkpoint was retained at the time for its measured quality/control tradeoff.

The [512-image stratified candidate](../checkpoints/conditional-stratified-512-32x32-step8000/README.md)
covers all 75 observed training color/shape pairs and improves correct color edits
from 12.5% to 29.7% at the same update budget. Its validation KID worsens to 0.1047
and the full conditioning gate fails, so it does not replace the demo checkpoint.

The [512-image continuation to 16k updates](../checkpoints/conditional-stratified-512-32x32-step16000/README.md)
reduces validation KID to 0.03294 and improves original-prompt accuracy, with the
same architecture. It fails the prospective unedited-attribute preservation
gate, so it was not promoted at the time.

The [matched caption-order experiment](../checkpoints/caption-order-512-32x32-step18000/README.md)
reduces sensitivity to clause order but worsens color control and KID, so it is
rejected. Its canonical 18k control improves KID to 0.02446, while failing the
then-current demo acceptance margins and was not promoted.

The [eight-target acquisition diagnostic](../checkpoints/attribute-learning-8-32x32-step8000/README.md)
separates full-caption reconstruction from attribute control. Fixed-order training
reconstructs all original-order targets but fails color dependence and reordered
prompts. Mixed-order training improves reordered reconstruction but fails every
color/shape-dependence check. Neither network is promoted; inference prompts are
passed through unchanged.

The [dedicated decoder-attention pilot](../checkpoints/decoder-attention-512-32x32-step18000/README.md)
adds independent 16×16 text attention with 1.53% more parameters. Its matched
16k-to-18k continuation fails semantic improvement and preservation confidence,
while quality and order stability remain similar. The branch is not adopted in
the production architecture or demo; its checkpoint and complete evidence are
preserved.


The [512-image / 32k experiment](../checkpoints/conditional-stratified-512-32x32-step32000/README.md)
matches the previous demo's 1,000 mean exposures per training image. It improves KID to
0.01642 and color-edit success to 68.75%, but fails the original preservation and diversity
promotion criteria. The user subsequently selected it for the demo, prioritizing image
quality and color control. Attribute control is the next improvement priority.


A [training-caption audit](../experiments/results/hair-label-audit/README.md) found
inconsistent hairstyle and facial-hair descriptions. These labels are corrected
for future training; the local training vocabulary has been regenerated. This
does not update the current demo's learned weights or resolve the reported
short-prompt issue yet. Quality comparisons now require identical actual prompt
text, so old scores must not be mixed with a corrected-caption panel.


The [corrected-caption 512-image / 32k run](../checkpoints/conditional-corrected-labels-512-32x32-step32000/README.md)
completed training and matched-text evaluation. KID is 0.01473 versus the
reevaluated demo's 0.01643; improvement is not established by the paired interval.
Color-edit success is 74.22% versus 69.53%, with inconclusive confidence bounds.
The exact reported short prompt and the short beard/hair review still fail.
At evaluation time the original-label 512/32k demo was retained; the user subsequently selected the corrected-label checkpoint explicitly.
