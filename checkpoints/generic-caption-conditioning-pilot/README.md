# Generic-caption conditioning pilot

Completed local matched comparison after the user-selected GELU demo replacement
(commit66e63dc). Both arms start from exact selected weights, use fresh identical
RNG/AdamW state and receive3,756 updates/60,000 presentations on5,000 images.
The candidate changes training captions and faithful coarse supervision together;
it does not isolate either change. Architecture, parameters, teacher/judge and
GELU/MSE/CE are unchanged. Inference receives the exact supplied text.

Candidate checkpoint: `candidate/checkpoint.pt`, SHA256
`25d3321a6f539d8d0407fed78cf1e9e8ae22746e227bb0ea19105a016a17bb9b`.
Control: `control/checkpoint.pt`, SHA256
`6bad041bb7c43ba21bdf22acd5bfc9abbbe5ff7035bbf469ba401100ee9ee935`.
At experiment completion the demo remained on the semantic parent. The user
subsequently explicitly selected this candidate for the demo, accepting the
complete-caption tradeoffs below. Current demo:
`checkpoints/generic-caption-conditioning-pilot/candidate/checkpoint.pt`.
This subsequent selection does not change the historical acceptance results
or the `demo.changed_in_this_experiment=false` record in the frozen report.

On24 new four-attribute requests×four seeds, candidate long-hair accuracy
improves34.38%→84.38%; joint four-attribute accuracy18.75%→44.79%.
Face color78.13%, shape68.75%, length90.63%, hair color90.63%, beard82.81%,
glasses70.31%. The frozen relative pilot succeeds; the absolute per-field70%
and exploratory visual goals fail. The user's approximate70% preference does
not erase the relative gains. Visually unclear beard/glasses and lower
complete-caption shape accuracy83.59%→71.88% remain material limitations.

Matched512 full-panel KID improves0.025630→0.021639, delta−0.003991,
paired95% interval[−0.005700,−0.002343]. Lower is better. This is validation-panel
uncertainty, not replication over independent training runs. Human review is
pending; assistant visual review is exploratory.

See `final-report.json`, the full actual-text evaluation rows, concealed-column
visual ratings saved before identities, complete-caption retention and quality
panels. `reference-inputs/` contains the exact historical comparison inputs;
`quality-candidate/features.pt` and reference features allow recomputing KID.
Raw CartoonSet images and Inception weights are not bundled.

`frozen-experiment.zip` preserves runtime avatar/experiment/test sources, the
original orchestration driver and analysis scripts. `protocol.json` retains
original hashes: do not update them to fit current code. To replay the original
experiment, restore runtime files under `data/runs/generic-caption-conditioning/
runtime`, source/data inputs at their recorded relative paths, and the archived
original driver at `experiments/generic_caption_conditioning.py` in a separate
checkout; symlink runtime data/checkpoints to that checkout. Keep the parent
weights and probes from their published packages and restore the same dataset
and environment. Existing checkpoints require exact resume provenance.
The original driver has a latent NumPy boolean JSON issue; the archived
output-only adapter handles it. The production driver fixes native bool casting
after original-source archival. Preflight155 and final production156 tests pass;
`production-validation.json` records the final tested source hashes.

To sample the selected candidate explicitly:

```sh
.venv/bin/python -m avatar_diffusion.sample_conditional \
  --checkpoint checkpoints/generic-caption-conditioning-pilot/candidate/checkpoint.pt \
  --prompt "a cartoon avatar with long hair, auburn hair, with facial hair, with glasses." \
  --seed 42 --output data/runs/generic-candidate.png
```
