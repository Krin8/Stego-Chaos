# Round 12 · matched calibration and freeze

All patients informed earlier choices. Every score is exploratory. Label-free inference with label-assisted development choices. Native masks and pooled pixels within patient; equal patient weight, sample SD. No external data accessed.

## Matched CT comparison, all 20 patients, 448 input

| Arm | OOF liver IoU % ± SD | OOF liver Dice % ± SD | Thresholds in folds 1–5 (edge flags) | N3 abstentions fits / patients / slices |
|---|---:|---:|---|---|
| base | 84.409 ± 2.166 | 91.531 ± 1.274 | 0.3 (interior), 0.3 (interior), 0.3 (interior), 0.3 (interior), 0.3 (interior) | n/a |
| shift | 85.990 ± 2.249 | 92.452 ± 1.296 | 0.25 (interior), 0.3 (interior), 0.3 (interior), 0.3 (interior), 0.3 (interior) | n/a |
| B12 | 85.602 ± 1.922 | 92.231 ± 1.114 | 0.3 (interior), 0.3 (interior), 0.3 (interior), 0.3 (interior), 0.3 (interior) | 0/1, 0/20, 0/2341 |
| V12 | 84.684 ± 2.078 | 91.694 ± 1.211 | 0.3 (interior), 0.3 (interior), 0.3 (interior), 0.4 (interior), 0.3 (interior) | 0/1, 0/20, 0/2341 |

Both K8 arms use all 20 imagesets for label-free fitting and N3 naming. All slices and patients, including abstentions, are scored. The 2,327 earlier B12 predictions used a different fit cohort and were excluded. Dense base and shift have no fit. Only thresholds are selected inside the matched CT comparison.

| Paired OOF difference (first minus second) | Liver IoU points [99% CI] | Dice points [99% CI] |
|---|---:|---:|
| base − shift | -1.581 [-1.948, -1.190] | -0.921 [-1.131, -0.696] |
| base − B12 | -1.193 [-1.720, -0.668] | -0.700 [-1.013, -0.392] |
| base − V12 | -0.276 [-0.967, +0.406] | -0.163 [-0.572, +0.235] |
| shift − B12 | +0.388 [-0.275, +1.065] | +0.221 [-0.163, +0.613] |
| shift − V12 | +1.305 [+0.591, +2.021] | +0.758 [+0.346, +1.171] |
| B12 − V12 | +0.917 [+0.364, +1.497] | +0.537 [+0.212, +0.874] |

## Bracketed retuning of dense base

| Sequence | Frozen V3.1 scale/τ | OOF tuned IoU | Gain points [99% CI] | Five fold choices (edge flags) | All20 (edge flags) | Folds differ /5 | Freeze outcome |
|---|---|---:|---:|---|---|---:|---|
| CT | 1/0.4 | 84.409 | +0.874 [+0.291, +1.426] | 1/0.3 (interior), 1/0.3 (interior), 1/0.3 (interior), 1/0.3 (interior), 1/0.3 (interior) | 1/0.3 (interior) | 0 | 1/0.4 retain |
| T1DUAL | 1/0.5 | 38.299 | +5.257 [+2.702, +7.471] | 0.5/0.3 (τ), 0.5/0.3 (τ), 0.5/0.3 (τ), 0.5/0.3 (τ), 0.5/0.3 (τ) | 0.5/0.3 (τ) | 0 | 0.5/0.3 adopt |
| T2SPIR | 0.5/0.4 | 42.673 | +0.443 [-1.734, +3.003] | 0.25/0.3 (scale,τ), 0.25/0.3 (scale,τ), 0.25/0.3 (scale,τ), 0.25/0.3 (scale,τ), 0.25/0.3 (scale,τ) | 0.25/0.3 (scale,τ) | 0 | 0.5/0.4 retain |

Bootstrap uses 10,000 paired patient resamples, seed 20261015; no multiplicity correction. MRI objective averages liver, right kidney, left kidney and spleen equally. Round 9’s CT threshold 0.40 was at its lower grid edge. Round 12 searches both sides. No edge triggered a grid extension.

## In-sample grid, all arms

| Sequence | Arm | Scale | Threshold | Mean pooled IoU % | Mean pooled Dice % |
|---|---|---:|---:|---:|---:|
| CT | base | 1 | 0.5 | 80.589 | 89.235 |
| CT | base | 1 | 0.4 | 83.534 | 91.015 |
| CT | base | 1 | 0.3 | 84.409 | 91.531 |
| CT | base | 1 | 0.25 | 83.889 | 91.223 |
| CT | base | 1 | 0.2 | 82.580 | 90.442 |
| CT | base | 1 | 0.15 | 79.710 | 88.683 |
| CT | shift | 1 | 0.5 | 82.173 | 90.198 |
| CT | shift | 1 | 0.4 | 84.842 | 91.786 |
| CT | shift | 1 | 0.3 | 86.093 | 92.513 |
| CT | shift | 1 | 0.25 | 86.017 | 92.466 |
| CT | shift | 1 | 0.2 | 85.318 | 92.057 |
| CT | shift | 1 | 0.15 | 83.365 | 90.902 |
| CT | B12 | 1 | 0.5 | 78.812 | 88.122 |
| CT | B12 | 1 | 0.4 | 83.505 | 90.994 |
| CT | B12 | 1 | 0.3 | 85.602 | 92.231 |
| CT | B12 | 1 | 0.25 | 85.238 | 92.019 |
| CT | B12 | 1 | 0.2 | 83.601 | 91.053 |
| CT | B12 | 1 | 0.15 | 80.186 | 88.981 |
| CT | V12 | 1 | 0.5 | 82.031 | 90.113 |
| CT | V12 | 1 | 0.4 | 84.806 | 91.767 |
| CT | V12 | 1 | 0.3 | 85.022 | 91.892 |
| CT | V12 | 1 | 0.25 | 83.809 | 91.175 |
| CT | V12 | 1 | 0.2 | 81.615 | 89.855 |
| CT | V12 | 1 | 0.15 | 78.002 | 87.611 |
| T1DUAL | base | 0.25 | 0.3 | 21.810 | 31.532 |
| T1DUAL | base | 0.25 | 0.4 | 9.178 | 14.326 |
| T1DUAL | base | 0.25 | 0.5 | 3.346 | 5.824 |
| T1DUAL | base | 0.25 | 0.6 | 0.499 | 0.954 |
| T1DUAL | base | 0.5 | 0.3 | 38.299 | 52.402 |
| T1DUAL | base | 0.5 | 0.4 | 34.274 | 47.170 |
| T1DUAL | base | 0.5 | 0.5 | 25.971 | 37.062 |
| T1DUAL | base | 0.5 | 0.6 | 17.083 | 25.667 |
| T1DUAL | base | 1 | 0.3 | 29.762 | 41.061 |
| T1DUAL | base | 1 | 0.4 | 32.365 | 44.653 |
| T1DUAL | base | 1 | 0.5 | 33.042 | 45.733 |
| T1DUAL | base | 1 | 0.6 | 29.510 | 41.695 |
| T1DUAL | base | 2 | 0.3 | 26.429 | 36.691 |
| T1DUAL | base | 2 | 0.4 | 28.990 | 39.698 |
| T1DUAL | base | 2 | 0.5 | 28.930 | 39.836 |
| T1DUAL | base | 2 | 0.6 | 26.688 | 37.586 |
| T2SPIR | base | 0.25 | 0.3 | 42.673 | 55.971 |
| T2SPIR | base | 0.25 | 0.4 | 27.993 | 38.402 |
| T2SPIR | base | 0.25 | 0.5 | 12.072 | 17.910 |
| T2SPIR | base | 0.25 | 0.6 | 3.717 | 6.322 |
| T2SPIR | base | 0.5 | 0.3 | 36.174 | 50.164 |
| T2SPIR | base | 0.5 | 0.4 | 42.230 | 56.363 |
| T2SPIR | base | 0.5 | 0.5 | 39.539 | 52.261 |
| T2SPIR | base | 0.5 | 0.6 | 32.876 | 44.087 |
| T2SPIR | base | 1 | 0.3 | 20.043 | 27.870 |
| T2SPIR | base | 1 | 0.4 | 25.341 | 34.617 |
| T2SPIR | base | 1 | 0.5 | 31.272 | 42.419 |
| T2SPIR | base | 1 | 0.6 | 35.882 | 48.048 |
| T2SPIR | base | 2 | 0.3 | 18.448 | 25.746 |
| T2SPIR | base | 2 | 0.4 | 21.378 | 28.966 |
| T2SPIR | base | 2 | 0.5 | 24.166 | 32.180 |
| T2SPIR | base | 2 | 0.6 | 26.318 | 34.751 |

## EAGLE closure, access and remaining uncertainty

EAGLE_SUMMARY.md and CT_VALIDATION_LEDGER.md document six EAGLE audits and historical CT patient use. The refreshed verification is in offline_recovery/tree_verification.json. Local and Drive roots share the same underlying directory. Independent remote backup and exhaustive unlogged historical label opens remain UNVERIFIED.
Stage A opened zero raw labels. Stage B opened 3333 native scoring masks; see stage_b_ledger.json for each sequence, patient and path. cv_results.json gives every held-out result, selected cell, edge flag and CI. native_patient_scores.csv contains pooled counts, IoU and Dice for every grid cell. External generalization remains UNVERIFIED.

New freeze and diff: FROZEN_V32.md, FROZEN_V32.diff, FROZEN_V32.sha256.

## Verification after scoring

The post-seal scoring input verification also read and hashed the same 3,333 masks. LABEL_USE_LEDGER.json distinguishes those reads from 3,333 scorer reads. No additional patients or external images were used.

- CT: 80/80 overlapping Round 9 patient/organ/cell records reproduced TP, FP and FN exactly; maximum absolute IoU difference 0.00000000 points.
- T1DUAL: 720/720 overlapping Round 9 patient/organ/cell records reproduced TP, FP and FN exactly; maximum absolute IoU difference 0.00000000 points.
- T2SPIR: 720/720 overlapping Round 9 patient/organ/cell records reproduced TP, FP and FN exactly; maximum absolute IoU difference 0.00000000 points.

Final evidence manifest SHA-256: ed6ce56c0abfdfc010c2aa126b420f24607866aa78394c1c339205b6db745061.
