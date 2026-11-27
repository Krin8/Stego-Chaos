# Round 17 class-wise extension

Status: post-hoc exploratory development analysis. Do not modify Round 17 or earlier artifacts. Scope is the same 128 AMOS DEVELOPMENT cases, five patient-group folds and every-third-slice rows used by Round 17 S0d K=32. TEST and MRI remain unopened.

## Question

Measure liver, spleen, and background IoU/Dice for a three-class extension of Round 17 S0d K=32 ROI K-means. This remains label-assisted development analysis, not a label-free result or external estimate.

## Stage A: image/features only

Use the existing Round 17 ROI feature caches and saved K=32 centres for each fold. Do not refit K-means. Assign all development patches for every fold by the same nearest-centre procedure, inverse each categorical map to the native 512x512 frame by the frozen ROI nearest-neighbour rule, and assign outside-ROI pixels to background. Seal the fold/case cluster maps and their hashes before reading any derived target values.

## Stage B: DEVELOPMENT labels only

1. For each fold, keep the original Round 17 S0d K=32 spleen subset unchanged.
2. Using only that fold's training cases and their liver labels, select a liver subset from clusters not in the spleen subset. Reuse Round 17's exact best-subset rule: sort eligible clusters by decreasing TP/FP ratio, then ascending cluster ID; evaluate all prefixes, maximize pooled liver IoU, and keep the earlier prefix on an exact tie. The empty subset is allowed.
3. Hash the fold's liver-subset selection record before opening any held-out target cache.
4. Held-out predictions assign the original spleen subset to spleen, the disjoint selected liver subset to liver, and all remaining clusters to background. Ground-truth background is every pixel whose label is neither liver nor spleen; other AMOS organs are collapsed into background.
5. Score all three classes on the held-out cases. Also verify that the reproduced spleen-only S0d K=32 scores match Round 17's recorded per-case values; report any mismatch.

Use the existing Round 18 derived target caches, verify their receipts and hashes, and log every value read by case, fold, role and purpose. No raw archive label member is opened. No TEST/MRI inputs are accessed.

## Metrics

Every-third sampled slices; native 512x512 pixels. For each class, calculate per-case pooled-pixel IoU/Dice, then report the mean and sample SD across cases, per-fold means, and overall micro IoU from pooled counts. Report class confusion totals and selected liver subsets. No parameters or K-means centres are selected on held-out labels.
