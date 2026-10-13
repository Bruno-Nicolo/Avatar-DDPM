# Reported demo prompt regression

The user reported reduced adherence after the explicit switch from 128/8k to
512/32k, using seed 42 and this exact prompt:

> a cartoon avatar with a round face, with facial hair, long curly hair.

The current demo CLI reproduces the current checkpoint output bit for bit.
Both model outputs repeat exactly. All words are known; the request uses 18 of
82 tokens. No checkpoint-loading, token-limit or unknown-word bug was found.

Assistant visual inspection finds no clear beard in the current result and
limited curl definition. The previous result also has ambiguous facial hair;
it should not be classified as fully correct. The matched specific-beard and
short/long-hair variants expose contextual sensitivity. Four-seed inspection
shows that both models react to hair changes; the current model can retain
side hair for a short-hair request. These examples establish an unresolved
compliance limitation, not a universal regression across prompts.

Training never uses the exact phrases `with facial hair` or `long curly hair`
in either checkpoint. Labels use specific beard/mustache descriptions and
`long tight curls`. Every training caption describes all 18 attributes in a
fixed order. This differs from the user's short request. These observations
support testing text generalization; they do not prove the cause of the
old/new difference. No input rewriting is introduced.

The earlier KID and color/face-shape evaluations did not test short-prompt
hair or beard compliance. Better values on those panels cannot establish
better general prompt adherence. Preserve the measured gains and this limitation.

`comparison.png` shows the exact old/new request. `diagnostic.png` compares nine
explicit requests, with all actual text recorded in `variants.json`.
`seed-comparison.png` compares user/short-hair/no-beard requests at seeds
0/1/7/42. `seed-sensitivity.json` reports pixel differences, not semantic scores.
The complete variants additionally specify other attributes and cannot isolate
caption-length effects. `diagnosis.json` records observations and limitations.
No automated hair/beard classifier is validated for this case; no passing semantic
regression test or learned-model fix is claimed.

Reproduce the exact request with the unchanged sampler:

```sh
.venv/bin/python -m avatar_diffusion.sample_conditional \
  --checkpoint checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt \
  --prompt "a cartoon avatar with a round face, with facial hair, long curly hair." \
  --seed 42 --output data/runs/previous-demo-user-prompt.png

.venv/bin/python -m avatar_diffusion.demo \
  "a cartoon avatar with a round face, with facial hair, long curly hair." 42
```

The current user-selected demo remains unchanged. The next experiment should
include this exact request and matched short beard/hair counterfactuals, with
attribute-preservation review. Existing rejected partial-caption or attention
pilots are not adopted on this diagnosis. No new training is started.
