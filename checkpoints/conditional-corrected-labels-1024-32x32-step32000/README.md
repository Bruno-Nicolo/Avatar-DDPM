# Corrected captions: 1024 images, 500 epochs

Training completed from scratch for 32,000 updates, batch16, 512,000 examples
and exactly 500 epochs. Final validation noise MSE: 0.01027946. Training CPU time:
6,307.27 seconds (105.12 minutes), excluding validation and sampling.

This run doubles the previous corrected512 training selection while keeping total
updates/examples, architecture, optimizer, vocabulary and initialization unchanged.
All baseline512 images are retained. Initial weights and initial validation MSE
match exactly; final training-noise RNG state matches. Source hashes, finite losses
and weights, full batches, validation IDs and epoch-sampler cursor are verified.
Numeric metadata fingerprint alone does not bind caption semantics; the frozen
protocol separately records caption source hashes and the regenerated vocabulary.

The explicit baseline is `../conditional-corrected-labels-512-32x32-step32000`.
The 129-token vocabulary and 82-token capacity are identical. Captions remain
complete and fixed-order; no architecture change, dropout, prompt rewriting,
caption augmentation or CFG is included.

## Matched final evaluation

Both models use identical actual corrected validation prompts, seeds, feature
extractor and baseline-derived edit targets. Baseline caches pass provenance
checks and exact first-sample replay. All 32 short,32 preservation and 24 supplementary
prompt/seed cases were inspected; every sample is retained.

| Measure | Corrected512 baseline | Corrected1024 candidate |
|---|---:|---:|
| KID subset mean, lower is better | 0.01473413 | 0.01125856 |
| Full-panel KID | 0.01415542 | 0.01074477 |
| Color-edit success | 74.22% | 76.56% |
| Shape-edit success | 5.47% | 11.72% |
| Shape preserved during color edits | 54.69% | 70.31% |
| Color preserved during shape edits | 93.75% | 92.97% |
| Original-color accuracy | 76.56% | 75.78% |
| Seed-change RMSE | 0.05049 | 0.07102 |

Full-panel KID delta is −0.00341066, paired95 interval
[−0.00506802,−0.00186686]: quality improves on this validation panel. The
shape-preservation gain during color edits is +15.63 points [6.25,25.00].
Color-edit gain +2.34 points [−4.69,11.72] is inconclusive but passes the −5-point
non-inferiority margin. Shape-edit gain +6.25 points [−0.78,12.50] remains
inconclusive. Original-color delta −0.78 points [−8.59,7.81] fails the
non-inferiority confidence gate; this does not establish an actual regression.

Fresh exploratory blind 32-case short ratings, with uncertain counted as failure:
beard correctness 40.63%→50.00%, length 37.50%→37.50%, texture 0%→0%; mean 26.04%→29.17%.
The mean gain fails the required 10 points. The exact user prompt seed42 remains
without clear requested facial hair; long/curly hair remains uncertain. Texture0%
means no case was clearly correct under this review, not proof that all images
lack any curls. These are assistant ratings, not independent human validation.

All 12 supplementary prompts with both seeds confirm unresolved order sensitivity
and short-prompt compliance. Both corrected models map freckles,violet,stubble,
loose to unknown tokens. Some unedited hair/eyewear details change in the32 edit
triples; full independent visual preservation is not established.

The prospective decision is **failed** despite demonstrated quality and partial
conditioning gains. The demo stays on corrected512, and no 48k continuation is
started. One training seed and prompt-panel uncertainty limit generalization.
See decision.json, quality-comparison.json, semantic-comparison.json,
short-review.json, preservation-review.json and prompt-review.json. Training and
assessment are complete; the monitoring heartbeat is no longer needed.


The user subsequently explicitly selected corrected1024/32k for the demo after reviewing these results. The checkpoint is now used explicitly; the original failed experimental acceptance decision and all short-prompt/preservation limitations remain unchanged.
