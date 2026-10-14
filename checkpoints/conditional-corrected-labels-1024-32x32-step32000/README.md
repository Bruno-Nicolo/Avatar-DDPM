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

Evaluation is in progress under `experiments/evaluate_corrected_1024.py`:
512 matched actual-text validation KID samples, paired color/shape edits with
baseline training-pair targets, the frozen32 short cases, and24 prompt/seed cases
covering short, complete, reordered and OOV requests. Baseline caches are reused
only after checkpoint/evaluator/config/text/target checks and exact sample replay.
Visual preservation review and the final prospective decision remain pending.
The demo stays on the user-selected corrected512 model until evaluation finishes.
Noise MSE alone does not establish better image quality or prompt adherence.
