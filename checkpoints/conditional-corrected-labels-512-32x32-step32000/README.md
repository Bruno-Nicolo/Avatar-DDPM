# Corrected hair/beard captions: 512 images, 32k from scratch

This final checkpoint uses visually corrected hair/facial-hair descriptions and
a regenerated train-only 129-token vocabulary. The 512 training IDs, 32k updates,
512,000 examples, 1,000 exposures, network widths/depth, optimizer and inference
are unchanged. Six fewer token embeddings reduce parameters 413,827 → 413,443;
initial weights differ despite seed42. This is not a paired-initial-weight test.

Training takes 5,663.19 seconds on CPU. Validation noise MSE goes from 1.187609
to 0.012551. The final checkpoint is selected prospectively, not by intermediate
samples. SHA256 is `433216c32198b7873a3a1b9b6bb7562c0ac8ba34d0c4dcb2161e5796b48098e0`.

Both current demo and candidate were reevaluated on identical corrected requests.
Do not compare these metrics directly to reports using old caption descriptions.
KID subset means are 0.01642802 (current) and 0.01473413 (candidate). Full-panel
KID delta is −0.00177671, 95% paired interval [−0.00379409, +0.00009461]: quality
non-regression passes, but improvement is not established at 95% on this panel.
Color-edit success is 69.53% → 74.22%, delta +4.69 points [−10.16, +22.68];
original-color accuracy is 76.56% for both, interval [−14.06, +12.50] points.
Thus the declared 5-point color non-inferiority confidence gates fail, without
establishing a color regression. Shape-edit success remains 5.47%. Seed RMSE
0.05394 → 0.05049 is descriptive and secondary under user priorities.

The 32 frozen short cases were rated with randomized columns before opening the
model key. Exploratory assistant scores (uncertain=failure) are beard 75.0%→40.63%,
hair length 65.63%→37.5%; texture is uncertain or incorrect in all cases for both.
This is not human validation or a general-language benchmark. The exact user
prompt at seed42 has no clear facial hair and does not pass the declared gate.
Another32 full-prompt color/shape-edit cases were visually reviewed. Independent
preservation remains incomplete; shape-control improvement is not established.

The demo initially remained on the previous checkpoint after this experiment.
The user subsequently explicitly selected this corrected-caption checkpoint for
the demo, accepting partial gains despite the failed acceptance result. Correcting
supervision does not by itself teach short requests or unseen word combinations.
The historical partial-caption pilot remains rejected. The next useful intervention
is a separate, prospectively declared matched short-caption continuation using
these corrected labels; no architectural addition is justified by this result.

`experiment.json` freezes the protocol. `decision.json`, `short-review.json` and
`preservation-review.json` preserve the failed acceptance result. Raw semantic and
quality samples/features, actual prompt text, control reports/features, all 64
visual cases, longest 82-token sample, initial state and runtime integrity checks
are included. All weights/losses are finite; the first generation and all 512
probe predictions reproduce exactly. Training/validation IDs match the current
demo; the final noise-generator state matches. Caption-label/source/vocabulary
hashes are verified. Probe geometry sensitivity, one training seed, altered
initialization and assistant ratings limit causal and semantic claims.

Training/evaluation commands are in `experiments/README.md`. `evaluation-report.py`
records validated configuration differences and report preparation; it is an audit
script that overwrites intermediate review/decision state if rerun. Preserve the
final ratings instead of rerunning it in this bundle. `SHA256SUMS` covers all files.
