# Round 25 — spleen naming comparison on sealed high-K clusters

Status: exploratory development analysis. No training, feature extraction, K-means refit, or changes to earlier artifacts.

## Question and scope

Compare three ways to name spleen clusters on the same sealed Round 18 global B12 K-means assignments: (1) fold-wise binary Hungarian mapping, (2) N1 only, and (3) N2 only. Evaluate K=24 and K=32 separately. Use the Round 18 five outer folds, its 128 AMOS development cases, and its every-third-slice rows. Locked TEST cases and MRI are excluded.

This test isolates naming. Reuse the Round 18 fold/K centers, temperatures, cluster IDs, and crop metadata. Do not refit centers or change assignments. Render each selected cluster's soft probability through the unchanged Round 18 F1 chain at the already declared spleen threshold 0.30; no threshold selection or other tuning. If a naming rule yields no cluster, its spleen mask is empty. Report patient-pooled native-frame IoU and Dice per case, mean and sample SD across cases, per-fold means, naming IDs, and abstention counts. Compare against the recorded Round 18 N3 empty-mask baseline (0 IoU).

## Naming arms

1. **Hungarian:** For each outer fold and K, form a pixel confusion matrix with K cluster rows and two target columns (spleen, non-spleen) using only that fold's training-case labels on the same sampled rows. Apply maximum-weight rectangular Hungarian assignment. Assign the matched spleen cluster to spleen; the matched non-spleen cluster and all unmatched clusters to non-spleen. Freeze this fold mapping and apply it to held-out cases. This is a binary, overcluster-aware adaptation for K>2; it is not the literal K=classes STEGO setting. The only cluster rendered as spleen is the cluster matched to spleen.
2. **N1 only:** Use the sealed fold/K Round 18 text-prompt spleen cluster ID; do not require agreement with N2.
3. **N2 only:** Use the sealed fold/K Round 18 anatomical spleen cluster ID; do not require agreement with N1.

N1 and N2 decisions remain label-free. Hungarian is label-assisted through the training-fold mapping. Held-out labels are scoring-only for all three arms. No per-image mapping is used.

## Scoring and label controls

For each fold, Hungarian mapping uses only the 102 outer-training development cases; scores are computed on the 25 or 26 held-out cases in that fold. Use existing Round 18 derived target caches and sampled-row metadata; do not reopen or decode AMOS archive labels. Read only every-third-slice rows. No TEST labels or features, and no MRI inputs, are accessed. Record case, fold, role, sampled rows, and purpose for each derived target-cache access.

Reconstruct per-cluster soft probabilities using the sealed B12 features, sealed centers, sealed training-fit temperature, and Round 18 formula `exp(-(d-min(d))/T)`, normalized across clusters. Render the chosen cluster probability by the existing inverse-crop, guided-filter, threshold-0.30, largest-component, hole-fill and closing path. A sealed cluster-ID disagreement or input hash mismatch stops the run.

All three methods use the same fold/K fit, data rows, probability computation, threshold, and F1 code. No selection among methods follows held-out scoring. No CI or pass criterion is used; this is a descriptive comparison.

## Inputs and sealing

Before scoring, verify the Round 18 Stage A manifest and its SHA-256, the selected fold/K cluster archives, centers, naming records, fold membership, F1/rendering code, and Round 18 derived target-cache receipts. Hash all inputs used, outputs, per-case scores, and label-access ledger in a new Round 25 manifest. Stop on missing or mismatched inputs. Earlier audit artifacts remain read-only.
