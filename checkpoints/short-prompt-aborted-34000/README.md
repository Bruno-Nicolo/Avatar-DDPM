# Aborted short-prompt continuation pilot

The full-caption control completed 32k-to-34k training on the original caption
labels. Exact resume history/config/IDs match the source. Final validation MSE is
0.01315837. No quality or semantic acceptance was evaluated; this checkpoint must
not replace the demo.

The targeted-caption candidate was interrupted after original-image inspection
found inconsistent hairstyle and facial-hair supervision. No final candidate
checkpoint was saved. This is an aborted experiment, not a measured pass or fail
of the proposed caption policy. `decision.json` records the outcome.

The prospective protocol remains unchanged in `protocol.json`; original prototype
source and tests are in commit `7809e77`. They were removed from executable paths
because the uncompleted old-label experiment must not be run as a current policy.
The corrected-label audit is in `experiments/results/hair-label-audit/`.
