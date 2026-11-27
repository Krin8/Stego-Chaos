# Train-only representation and ablation readouts

Fixed before these additional fits: use exactly the 200 training anchors from feature_plan.json. All 156,800 patches are included in each fit. K=8, seed 0, n_init=3, max_iter=100, tol=1e-4, Lloyd. Compare reference final normalized tokens, raw concatenated EAGLE keys as supplied to its head, per-patch L2-normalized concatenated keys as supplied to affinity, the freshly initialized EAGLE head, and the saved batch-5000 head. These are train-set diagnostic fits, not replacements of the all-train fits or pipeline selections. Native train-only confusion matrices and optimal subsets quantify information in each partition; these in-sample scores are optimistic.

For the already declared color1/color0 300-batch diagnostic, fit the same K=8 model on the same 200 train images' codes and report the train-only optimal-subset score, normalized-code monitor and objective components. No validation evaluation or change of hyperparameters follows. Both arms are reported irrespective of score.

Gradient measurement: one fixed train batch of four anchors and their stored partners, dropout disabled, original objective and batch=5000. Report per-term semantic-head gradient norm; this is a mechanism diagnostic, not a training update. Report that the eigen loss and detached online-cluster probe have no direct semantic-head gradient.

Any short-run result does not establish the effect of removing color at 5,000 batches. Lack of collapse is not segmentation success. Exact reproduction of the original control's first 300 batches is checked from its saved log.
