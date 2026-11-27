# STEGO P1 training-loss audit — 2026-11-09

Scope: actual CT P1 implementation, not EAGLE. Existing sources, weights and caches were read only. New diagnostic uses three batches of 16 historical training patients (one slice per patient in each batch), imported project head/affinity/loss, CPU two threads, fixed seeds. No optimizer step and no label files were opened. Per-batch sample IDs, sampled-feature hashes, source hashes and measurements: diagnostics.json, produced by diagnose.py. These batches estimate mechanisms, not population performance or liver purity.

## Actual objective

Source: src2/reference_loss.py:51; src2/loss.py:11; src2/modules.py:49; src2/configs/train_config.yaml.

For normalized frozen features f and student codes z, define F_bij = cosine(f_bi,f'_bj). The helper computes A = F - mean_j(F) - mean_bij(F - mean_j(F)) + mean_bij(F). This is the pinned restored-global-mean centering. Let C_bij = cosine(z_bi,z'_bj).

L_t = mean[-max(C_bij,0) * (A_bij - b_t)].

L = 0.67 L_self + 0.25 L_adjacent + 0.63 L_random.

Shifts b = 0.794418 / 0.8869667053222656 / 0.797651. Self/random use full sampled matrices; adjacent uses the diagonal AFTER full spatial centering. Five random non-self image draws are averaged, not multiplied into the weight. Adjacent partners are same-patient physical-position offsets ±1/±2, aligned in normalized body-crop coordinates; this is not anatomical registration.

The feature affinity really comes from frozen image features; code cosine comes from the head. No CE, Dice, reconstruction, cluster-probe or object-NCE term enters this P1 objective. K8 is fitted afterward. Historical independent value/gradient check: audit/p1_clean_teacher/loss_check.json reports max term error 0 and max gradient error 1.1641532182693481e-10. That establishes arithmetic fidelity, not suitability for liver segmentation.

## Findings

### 1. Teacher dropout changes the calibrated supervision substantially — confirmed

src2/modules.py:16-21 drops feature channels separately for the two student branches and for the teacher. clean_teacher defaults to False; src2/train_segmentation.py:54 uses that default. Keep student dropout distinct from corruption of the teacher affinity.

On three fixed train batches, with the same head and RNG draws:

| Target features | Self attracts | Adjacent attracts | Random attracts | Weighted self / adjacent / random gradient norms |
|---|---:|---:|---:|---|
| Current dropped teacher | 19.52% | 36.47% | 1.88% | 0.03796 / 0.01784 / 0.06970 |
| Clean frozen teacher | 19.86% | 90.17% | 9.34% | 0.03655 / 0.01175 / 0.04874 |

Mean adjacent affinity changes from 0.87826 to 0.98045; random affinity from 0.47579 to 0.54200. The P1 shift was originally selected for ~90% clean adjacent attraction (audit/FIXES6.md:154). Thus dropout makes training markedly more repulsive than that calibration intended. Intra is less affected because each image is paired with itself using the same dropped feature tensor. Independent teacher masks affect cross-image comparisons differently.

Existing controlled result (audit/p1_clean_teacher/REPORT.md): on fit12/internal-holdout4 with independently fit readout and fit-only threshold selection, clean teacher = 86.492% IoU, control = 85.975%, frozen = 86.085%. Clean gains +0.517 over control, +0.408 over frozen, improving 3/4 patients versus each. This is one seed and four repeatedly used development patients; improvement is promising, not established across folds. At fixed .30 the same three arms score 85.836 / 84.166 / 86.085, illustrating why matched threshold calibration matters.

Recommendation: clean frozen features for affinity; preserve dropout only for student inputs. Existing --clean-teacher already implements this optional path. No default or checkpoint was changed here.

### 2. Training and deployment optimize different embeddings/geometries — confirmed; simple repair already tested and did not help

Training uses cluster1 + cluster2; deployment uses only unnormalized cluster2 (src2/modules.py:16-32). Their average patch cosine on this sample is 0.5951, not equality. Training compares code directions; deployed K-means and soft scores use squared Euclidean distances on raw vectors (src2/clustering.py:9-23, src2/fit_clusters.py:31).

On diagnostic batch 1, deployed code norm quantiles [min,5%,median,95%,max] are [0.12518,0.14901,0.20445,0.84858,1.16699]. The actual helper's loss changes by at most 1.79e-7 under positive per-sampled-vector rescaling, which can change Euclidean distances. This test is at the helper's sampled-vector level; varying scales before bilinear sampling need not leave the full objective identical.

But an earlier branch-only alignment test already scored 85.624% versus control 85.975% and frozen 86.085% on the internal four patients (audit/p1_training_alignment/REPORT.md). Do not sell that change alone as a fix. A coherent same-embedding/same-geometry training/readout is a new ablation; normalizing deployment also changes K-means and temperature and needs refitting.

### 3. Random repulsion has more gradient influence; this does not prove it is wrong

Current weighted random gradient norm is about 1.84x self and 3.91x adjacent in this small probe. With clean targets it is about 1.33x self and 4.15x adjacent. Mean self/random gradient cosine is positive (~0.667 current, ~0.841 clean); the terms are not simply cancelling. Gradients are with respect to all head parameters, at the shipped checkpoint, with training dropout enabled. These are not optimizer-update magnitudes or a basis for directly rescaling weights.

About 63.82% of self and 71.37% of random sampled code similarities are negative and receive zero gradient through the zero-clamp. However attractive-but-inactive pairs are only ~0.26% self and ~0.005% random with dropped targets (~0.26% and ~0.325% with clean targets). Therefore the measurements do not establish the clamp as the main cause. Removing it blindly could alter the collapse regime.

### 4. Loss reduction need not improve the deployed liver mask

The objective rewards pair relationships; it does not optimize N2's organ selection, eight-cluster compactness, probability calibration, guided refinement, or liver IoU. A pair on another organ and a pair on liver receive the same treatment given equal affinity. No label-free objective guarantees that its preferred grouping is the liver grouping. Strong raw BiomedCLIP information can be discarded by projection without violating this objective.

The new true five-fold result is 83.8713 ± 2.8119 native IoU for P1 + K8/N2 + F1 at fixed .30 (audit/p1_true_oof_20261109/RESULTS.md). Other top methods use different threshold-selection/readout rules; their table alone does not isolate a training deficit.

### 5. Missing context is a measured candidate, not a demonstrated cure

The current 1x1 head does not mix neighbouring patch features within its forward pass. The objective couples locations, but inference stays pointwise. Gate H0's supervised diagnostic improved from 81.5790 to 82.7871 patient-mean IoU (+1.2081, 13/16 improved) when adding the 3x3 context mean; it failed that screen's +2 point criterion. Adjacent-slice context gained +0.4949/+0.7159; explicit position/HU and eigenfeatures barely helped. Source: audit/eagle_h0/REPORT.md. These are probe diagnostics with a different readout, not predicted improvements to P1.

### 6. Operational limitations — confirmed by inspection

src2/train_segmentation.py:60 hardcodes the data RNG to seed0; row labels also hardcode seed0; src2/utils.py:58 rejects other seeds. A multi-seed study requires a separate explicit seed-support implementation. The trainer records collapse_detected but never breaks on it (lines 77-84). The monitor measures the full normalized head, while deployment uses the nonlinear branch; low mean cross-image patch cosine is not a liver-quality measure. These observations do not invalidate the completed healthy seed0 folds, but must be addressed before a robustness experiment.

## Recommended bounded development sequence

1. Reproduce control and clean-teacher on identical patient splits/readouts. Keep the three P1 terms, weights, centering and head budget fixed. This is the strongest evidence-backed change, and is already available as an opt-in flag. Replicate before treating +0.408 versus frozen as an advantage.
2. Measure structural preservation and geometry on the deployed embedding. A proposed STEGO extension is L_new = L_P1(clean targets) + lambda_keep * L_keep, where L_keep = mean[(cos(z_i,z_j) - stopgrad(cos(f_i,f_j)))^2] on a declared train-only pair sample. This anchors student pair geometry to the clean backbone and opposes gratuitous information loss. It is a hypothesis, not original STEGO or a tested improvement. A 70-D head may not preserve 768-D relations exactly; choose any weight rule before scoring, using training gradients only, and report distortion as well as final scores. Do not substitute EAGLE/pipeline-mask pseudo-label training while claiming STEGO.
3. Only if necessary, test a single small spatial-context module or conservative correspondence-confidence weighting separately. Body-frame co-location does not establish exact anatomy. There is no evidence here to justify a new arbitrary HU threshold, more repulsion, or a longer run as the first intervention.
4. Evaluate raw hard assignment AND refined masks, using identical fit patients, N2, K, geometry, F1, and calibration grids for frozen and trained features. Threshold selection belongs inside training folds. Refit the head and K-means within every held-out fold; report paired patient deltas and seed spread. Existing development patients have already informed choices, so even a win remains exploratory until external evaluation.

No new training was launched in this audit, and no existing pipeline file or parameter was changed. The goal of outperforming other methods is a testable objective, not a result that a loss edit can guarantee.

## Unverified

- Clean-teacher improvement across all five folds and multiple seeds.
- Benefit and safe weight of the proposed relation-preservation term.
- Benefit of consistent normalized deployment after clean-teacher training.
- Attribution of actual liver errors to individual gradients (this diagnostic reads no labels).
- Full-training population attraction rates; the new measurements use 48 anchor draws, not the prior 200-slice calibration population.
- Performance on an untouched external cohort.
