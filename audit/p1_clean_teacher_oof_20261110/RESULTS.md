# Clean-teacher P1 + F1: five-fold OOF evaluation

## Result

Each CHAOS CT patient was scored exactly once by a clean-teacher P1 head trained without that patient. This is an exploratory development-cohort OOF result; the same 20 patients have informed prior choices.

Native 512 is primary; 224 is secondary. Values are equal-patient mean of patient-pooled scores, with sample SD and min/max. The global pooled score is shown separately.

| Arm | Liver IoU mean ± SD [min, max] | Liver Dice mean ± SD [min, max] | Global pooled IoU / Dice |
|---|---:|---:|---:|
| Clean-teacher P1 + F1, native 512 | 85.68 ± 2.11 [82.62, 89.09] | 92.27 ± 1.22 [90.48, 94.23] | 85.60 / 92.24 |
| Ordinary P1 + F1, native 512 | 83.87 ± 2.81 [78.81, 88.73] | 91.20 ± 1.67 [88.15, 94.03] | 83.80 / 91.18 |
| Clean-teacher P1 + F1, 224 | 85.68 ± 2.10 [82.60, 89.09] | 92.27 ± 1.21 [90.47, 94.23] | 85.60 / 92.24 |
| Ordinary P1 + F1, 224 | 83.87 ± 2.80 [78.82, 88.73] | 91.20 ± 1.66 [88.16, 94.03] | 83.80 / 91.18 |

At native resolution, clean-teacher P1 is **85.68% ± 2.11% IoU** and **92.27% ± 1.22% Dice**. Compared with ordinary P1 under the same fixed-threshold OOF protocol, the patient-mean IoU difference is **+1.81 percentage points** and Dice difference is **+1.07 points**; clean teacher is higher on **19/20** patients. The global pooled IoU difference is **+1.81 points**. No confidence interval was predeclared or computed, so this is descriptive rather than a significance claim.

### Per-patient comparison (native pooled pixels)

| Patient | Slices | Clean-teacher IoU | Clean-teacher Dice | Ordinary P1 IoU | Ordinary P1 Dice | IoU delta (pp) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 93 | 89.09% | 94.23% | 87.35% | 93.25% | +1.74 |
| 2 | 81 | 89.04% | 94.20% | 87.51% | 93.34% | +1.54 |
| 5 | 95 | 88.04% | 93.64% | 86.50% | 92.76% | +1.54 |
| 6 | 82 | 85.91% | 92.42% | 83.64% | 91.09% | +2.26 |
| 8 | 98 | 82.89% | 90.64% | 79.46% | 88.56% | +3.42 |
| 10 | 107 | 85.81% | 92.36% | 83.40% | 90.95% | +2.40 |
| 14 | 93 | 82.62% | 90.48% | 80.60% | 89.26% | +2.02 |
| 16 | 89 | 86.80% | 92.93% | 86.51% | 92.77% | +0.29 |
| 18 | 106 | 83.69% | 91.12% | 81.72% | 89.94% | +1.97 |
| 19 | 90 | 83.87% | 91.23% | 80.71% | 89.32% | +3.16 |
| 21 | 170 | 88.71% | 94.02% | 88.73% | 94.03% | -0.02 |
| 22 | 101 | 87.66% | 93.42% | 86.53% | 92.78% | +1.13 |
| 23 | 180 | 86.67% | 92.86% | 85.23% | 92.03% | +1.43 |
| 24 | 96 | 83.30% | 90.89% | 81.24% | 89.65% | +2.05 |
| 25 | 118 | 82.93% | 90.67% | 78.81% | 88.15% | +4.11 |
| 26 | 107 | 85.57% | 92.23% | 83.46% | 90.98% | +2.12 |
| 27 | 182 | 85.22% | 92.02% | 84.45% | 91.57% | +0.77 |
| 28 | 102 | 84.58% | 91.65% | 83.31% | 90.90% | +1.27 |
| 29 | 154 | 84.81% | 91.78% | 83.95% | 91.27% | +0.86 |
| 30 | 197 | 86.36% | 92.68% | 84.32% | 91.49% | +2.04 |

## Exact protocol and fold checks

The only training change from ordinary P1 was `clean_teacher=True`: correspondence targets use the clean frozen BiomedCLIP features while the student head retains its existing behavior. This is not a mask-derived teacher. Each fold used a fresh seed-0 P1 head for 500 batches, K=8 fitted on its 16 training patients, label-free N2 naming, the existing F1 refinement, and fixed threshold 0.30. No labels selected the threshold.

| Fold | Held-out patients | Fit patients | Held-out slices | N2 cluster | Training/monitor status | Checkpoint SHA-256 |
|---:|---|---:|---:|---:|---|---|
| 1 | 16, 21, 24, 25 | 16 | 473 | C4 | 500/500; healthy | 8e2958710f0743364a9c0ec7bb67f466c53a72b360bd39924bdd97435d170f30 |
| 2 | 1, 22, 23, 26 | 16 | 481 | C3 | 500/500; healthy | 2c836d92284b685077711204f2336e2e7e3757e38a7be7dd642e5711b666a535 |
| 3 | 8, 27, 29, 30 | 16 | 631 | C2 | 500/500; healthy | 5731159482d97b78aafe34c4fc6dde3a8eb974eca2ca835aae7756b0ceb7ad1d |
| 4 | 10, 18, 19, 28 | 16 | 405 | C3 | 500/500; healthy | ff23b6e79a31a0bcaf5a97596da20c488123824c9624dba5303002d78924e259 |
| 5 | 2, 5, 6, 14 | 16 | 351 | C4 | 500/500; healthy | fad520a5c141c802cb02cb21e4a4fde7b9b8e343f15dba7c54f1a50fddf7b559 |

All five folds completed 500/500 batches; every scheduled collapse check was healthy. K8/N2 was fit separately within each fold from fit images only. Stage A sealed 2,341 unique held-out slice predictions with `labels_read=0` before scoring.

## Why the earlier 86.49% was not in the OOF top list

The earlier clean-teacher result of **86.49% ± 2.07%** came from one internal four-patient holdout and selected threshold 0.25 using its 12 fit patients. It was not five-fold OOF and did not use the same fixed threshold as ordinary P1 OOF. This new five-fold result is 85.68% ± 2.11% at fixed 0.30, so the earlier 86.49% should not be presented as the OOF estimate.

The ordinary P1 OOF comparison is protocol-matched (same folds, fixed 0.30, metrics and F1 chain). Other leaderboard methods may use fold-selected thresholds; compare those only after confirming their calibration procedure matches.

## Label-use ledger

- Stage A: 0 mask/label opens. Training objective, feature cache, K8 fitting, N2 naming, and held-out prediction did not read masks.
- Stage B: opened `audit/improve/scoring_masks_native.npy` once by row in metadata order; 2,341 rows covering all 20 patients, purpose: score sealed OOF predictions. The row-level ledger is `score_reads.jsonl`.
- Scoring mask digest: `6867155f8867ab8410f5e21ab7b3313cbfef9a2e285d7be15c6dc67b797de75c`; it matches the earlier recorded digest.

## Hashes

- protocol: `f51286900827f376cdee3c9202e408b59aea2cce382a977ab20a072e5f163289`
- stage_a_seal: `adf2b0b6ef8889b562b41c094d50acd8f75d734586e2395666e90f300578df69`
- metrics: `5fd5eae6e4c78cdc88290409a1b87946d3eea2d077666efb25959d750782738c`
- score_read_ledger: `eb6f154c3d438a243c617c97b9a286607d23bc9f6f15604ed123d7a033609234`
- scoring_mask: `6867155f8867ab8410f5e21ab7b3313cbfef9a2e285d7be15c6dc67b797de75c`
- prepared_manifest: `bf2d3faaf6aa96a827b597d219abdd5997fad72b5e3029676ed2836d02e7a3a6`

Detailed metrics and row-level reads are in `metrics.json` and `score_reads.jsonl`.
