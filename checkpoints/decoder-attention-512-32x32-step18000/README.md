# Independent decoder text attention: rejected continuation pilot

The added 16×16 decoder attention does not pass the prospective semantic gate.
Quality and order-stability non-regression pass, but there is no demonstrated
color-edit gain and the unedited-shape preservation margin fails. The production
architecture and demo checkpoint remain unchanged. No AdaGN or prompt rewriting
is used.

| Metric | Canonical 18k control | Decoder-attention 18k |
| --- | ---: | ---: |
| Color-edit success | 35.16% | 36.72% |
| Shape-edit success | 7.81% | 7.03% |
| Shape preserved during color edits | 60.16% | 58.59% |
| Color preserved during shape edits | 96.88% | 94.53% |
| Original color accuracy | 42.19% | 41.41% |
| Original shape accuracy | 18.75% | 18.75% |
| Seed-change RMSE | 0.08123 | 0.08052 |
| Validation KID, subset mean | 0.02446 | 0.02435 |
| Order-only RMSE | 0.12154 | 0.12125 |
| Parameters | 413,827 | 420,163 |

The color-edit difference is +1.56 percentage points, paired 95% interval
[−1.56, +5.47]; it fails both the >=5-point gain and positive-lower-bound
requirements. Shape preservation during color edits has interval [−5.47, +1.56]
points, crossing the −5-point margin. This classifier result does not itself
prove a geometric change: the frozen shape probe is photometrically sensitive.
The other semantic non-regression, original accuracy, diversity and <=2%
parameter-growth checks pass.

Full-panel KID is 0.023774 → 0.023619, paired difference −0.000155
[−0.000386, +0.000084]. Order RMSE ratio is 0.99763, difference interval
[−0.000800, +0.000228]. Both non-regression checks pass; neither interval
establishes improvement. Mean order error remains large in absolute terms.

## Controlled implementation and training

One dedicated attention residual reads the existing text tokens after `up16`.
The existing 8×8 attention remains. The new query width is 32, with four heads
and 64-wide text keys/values; weights are independent of the bottleneck.
The new output projection starts at zero. All pretrained weights and AdamW
moments transfer exactly; new parameters start fresh optimizer states. Their
initialization uses a separate seed without consuming the training RNG stream.

The source is the frozen 512-image 16k checkpoint. The previously frozen canonical
18k control supplies the matched 2,000-update comparison. Both arms use the same
512 IDs, 128 validation IDs, full canonical captions, batch16, learning rate
0.0002, base32, 100 diffusion steps and seed42. The final 18k checkpoint is used,
not the best-loss checkpoint. Both have seen 288,000 examples in total.

The runtime audit verifies identical complete training configurations, source
history prefixes, first continuation loss, final RNG states and sampler cursors.
Existing AdamW parameters reach step18000; new parameters reach step2000. The
new output projection learns nonzero weights. Both the initial prediction check
and the finite full 82-token prompt check pass. All 112 tests pass, including
gradient flow, padding masking, actual decoder placement, optimizer transfer
and rejection of unpaired or regressed decision inputs.

This is a finite continuation experiment, not a from-scratch comparison of
architectures. It does not prove that dedicated decoder attention can never help.
No additional training or architecture change is automatically adopted.

## Visual review and reproducibility

The assistant reviewed all 16 fixed validation prompts at seeds0/1, comparing
originals, color-only and shape-only edits in both arms. Four additional sheets
compare original, reversed and shuffled prompts. All eight sheets and the
labelled exploratory [review](visual-review/review.json) are preserved. The two
networks produce very similar results; many shape edits remain weak, some color
edits change hairstyle in both arms, and substantial order sensitivity remains.
This is not blind human validation and does not override the frozen gates.

The bundle contains final model/optimizer/RNG state, training history, explicit
architecture manifest, prospective protocol, runtime audit, all candidate
evaluation tensors and quality features, paired control tensors/features and
comparisons. The existing control checkpoint is referenced by hash, not copied.
No test/OOD image or CSV is read. See [experiment commands](../../experiments/README.md).

Load experimental weights through `experiments.decoder_attention`: the baseline
loader deliberately rejects their additional keys. The shared checkpoint config
describes the unchanged training setup; `experiment.json` identifies the actual
additional architecture. For example:

```sh
.venv/bin/python -m experiments.decoder_attention conditioning \
  --checkpoint checkpoints/decoder-attention-512-32x32-step18000/checkpoint.pt \
  --control checkpoints/conditional-pilot-128-32x32-step8000/checkpoint.pt \
  --probe checkpoints/conditional-full-32x32-step5000/attribute-probe.pt \
  --output data/runs/decoder-attention-reproduction
```

Use action `quality` with `--inception-weights` for the frozen 512-prompt KID
panel. Use `robustness` with `--evaluation` pointing to a complete conditioning
evaluation directory. All outputs must be new paths. Source hashes bind the
implementation to the protocol frozen before training in commit `f09ae69`.

Regenerate the review sheets from the archived tensors and original dataset:

```sh
PYTHONPATH=. .venv/bin/python checkpoints/decoder-attention-512-32x32-step18000/visual-review/render.py
```
