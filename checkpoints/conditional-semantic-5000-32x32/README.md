# User-selected semantic conditioning demo

This exact GELU checkpoint replaces the corrected1024 SiLU demo at the user's
explicit request. The choice prioritizes measured attribute control over image
quality. It is not an automatic promotion of the newest experiment and does not
change earlier failed acceptance decisions.

Checkpoint SHA256:
`ec771286dba1708b2078a56b2002cff19569e0c7809e8e30754d8386a10de56b`.

The model uses5,000 selected training images,129 vocabulary tokens and82-token
capacity, the original course U-Net architecture, GELU, noise MSE and weighted
image-level attribute CE. The last phase adds5,008 updates/80,000 presentations
from a common166-equivalent-pass parent, with conditioning-cell sampling with
replacement. Total lineage exposure is910,000 image presentations,182 equivalent
passes; these are not182 complete shuffled epochs. The saved checkpoint's local
step remains5008 and its optimizer/cursor provenance is unchanged.

| Complete-caption requested attribute | Previous demo | Selected checkpoint |
| --- | ---: | ---: |
| Face color | 89.84% | 89.06% |
| Face shape | 26.56% | 83.59% |
| Hair length | 56.25% | 79.69% |
| Hair color | 98.44% | 99.22% |
| Facial-hair presence | 94.53% | 96.88% |
| Glasses presence | 79.69% | 88.28% |

These are128 matched cases per field. Strict edit success also exceeds70% for
all six. Prediction preservation rises86.33%→90.28%, without guaranteeing
visual preservation. The paired512 full-panel validation KID worsens
0.010745→0.025630; delta+0.014886, paired95% interval[+0.012745,+0.017369].
Lower KID is better. The degradation remains within the separately declared
+0.02 tolerance; it does not establish image-quality improvement.

On32 short requests×4 seeds the selected checkpoint improves all six point
estimates but still fails the per-field70% target:67.19% face color,67.19% shape,
46.88% hair length,65.63% hair color,96.88% facial-hair presence and79.69% glasses.
Joint three-request accuracy rises10.16%→31.25%. The frozen judge recognizes
only3/7 real bald cases, so its generated bald0/16 is not a reliable visual
success estimate. Visible-hair length is30/48=62.5%, long7/24 versus short23/24.
Generic beard presence is not consistently clear visually. Independent human
review remains pending; assistant visual checks are exploratory.

`evaluation/` preserves decisions, measured tradeoffs and images. Complete
captions and broad length/presence criteria do not establish arbitrary free-text
or every hair-style combination. Inference uses the exact supplied text.

Use `.venv/bin/python -m avatar_diffusion.demo "prompt" 42` or `./demo.sh`.
Historical SiLU models remain available only through explicit reference loaders.
A new training phase must use strict weight-initialization provenance; changing
the demo does not authorize resuming an old run with different sources or data.

`training-sources.zip` preserves the exact sources recorded by the checkpoint,
with verified hashes. Strict future experiments use frozen forward sources
rather than weakening provenance checks after source edits.
