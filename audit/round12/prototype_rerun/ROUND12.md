# Round 12 · native scoring of the sealed prototype rerun

Both CT prototype arms improve on the corresponding K8 comparison under the declared protocols. P uses fold-local teachers and prototypes, whereas K8 uses all 20 patients’ images for fitting and naming. The paired difference therefore includes the change in fit scope. Only T1 meets the separate dense-base freeze criterion.

All results are exploratory. All patients informed earlier choices. Label-free inference with label-assisted development choices. D2’s teacher threshold of 0.30 was selected on historical train16 labels.

## Matched CT calibration

All 20 patients and 2,341 slices are included unconditionally. Scores pool native pixels within each patient, then give patients equal weight. Values are percentages with sample SD. Each threshold was selected on the other 16 patients.

| Arm | Fitting scope | OOF liver IoU ± SD | OOF liver Dice ± SD | Thresholds in folds 1–5 | N3 abstained fits / patients / slices |
|---|---|---:|---:|---|---|
| base | no fit | 84.409 ± 2.166 | 91.531 ± 1.274 | 0.30, 0.30, 0.30, 0.30, 0.30 | n/a |
| shift | no fit | 85.990 ± 2.249 | 92.452 ± 1.296 | 0.25, 0.30, 0.30, 0.30, 0.30 | n/a |
| B12 | transductive all-20 fit | 85.602 ± 1.922 | 92.231 ± 1.114 | 0.30, 0.30, 0.30, 0.30, 0.30 | 0/1 · 0/20 · 0/2341 |
| V12 | transductive all-20 fit | 84.684 ± 2.078 | 91.694 ± 1.211 | 0.30, 0.30, 0.30, 0.40, 0.30 | 0/1 · 0/20 · 0/2341 |
| P-B12 | fold-local teacher and prototypes | 86.382 ± 1.799 | 92.684 ± 1.034 | 0.20, 0.20, 0.20, 0.20, 0.20 | 0/5 · 0/20 · 0/2341 |
| P-V12 | fold-local teacher and prototypes | 85.384 ± 2.323 | 92.100 ± 1.353 | 0.20, 0.20, 0.15 (edge), 0.20, 0.20 | 0/5 · 0/20 · 0/2341 |

All ten P fits produced a liver prototype. P-V12 fold 3 selected the lower threshold edge. Empty outputs from an accepted fit remain in the estimate.

| Paired OOF contrast | Δ IoU [99% CI] | Δ Dice [99% CI] |
|---|---:|---:|
| P-B12 minus P-V12 | +0.998 [+0.479, +1.557] | +0.585 [+0.275, +0.918] |
| P-B12 minus B12 | +0.781 [+0.376, +1.198] | +0.453 [+0.219, +0.697] |
| P-B12 minus V12 | +1.698 [+1.163, +2.223] | +0.990 [+0.676, +1.297] |
| P-B12 minus base | +1.974 [+1.427, +2.594] | +1.153 [+0.832, +1.520] |
| P-B12 minus shift | +0.393 [-0.154, +1.066] | +0.232 [-0.086, +0.624] |
| P-V12 minus B12 | -0.218 [-0.862, +0.396] | -0.132 [-0.511, +0.226] |
| P-V12 minus V12 | +0.699 [+0.178, +1.228] | +0.405 [+0.097, +0.716] |
| P-V12 minus base | +0.975 [+0.359, +1.639] | +0.569 [+0.211, +0.957] |
| P-V12 minus shift | -0.606 [-1.261, +0.068] | -0.353 [-0.736, +0.040] |
| B12 minus V12 | +0.917 [+0.364, +1.497] | +0.537 [+0.212, +0.874] |
| B12 minus base | +1.193 [+0.668, +1.720] | +0.700 [+0.392, +1.013] |
| B12 minus shift | -0.388 [-1.065, +0.275] | -0.221 [-0.613, +0.163] |
| V12 minus base | +0.276 [-0.406, +0.967] | +0.163 [-0.235, +0.572] |
| V12 minus shift | -1.305 [-2.021, -0.591] | -0.758 [-1.171, -0.346] |
| base minus shift | -1.581 [-1.948, -1.190] | -0.921 [-1.131, -0.696] |

Both same-feature P-minus-K8 liver IoU intervals have lower bounds above zero. The protocol declares no P adoption decision. Paired patient percentile bootstrap, 10,000 resamples, seed 20261015, no multiplicity correction.

## Dense-base freeze gate

| Sequence | V3.1 scale/τ | OOF tuned IoU ± SD | Gain [99% CI] | Fold choices (scale/τ, edge) | All-20 choice (edge) | Folds differ /5 | Frozen scale/τ |
|---|---|---:|---:|---|---|---:|---|
| CT | 1/0.4 | 84.409 ± 2.166 | +0.874 [+0.291, +1.426] | 1/0.3 interior, 1/0.3 interior, 1/0.3 interior, 1/0.3 interior, 1/0.3 interior | 1/0.3 interior | 0 | 1/0.4 |
| T1DUAL | 1/0.5 | 38.299 ± 7.877 | +5.257 [+2.702, +7.471] | 0.5/0.3 threshold, 0.5/0.3 threshold, 0.5/0.3 threshold, 0.5/0.3 threshold, 0.5/0.3 threshold | 0.5/0.3 threshold | 0 | 0.5/0.3 |
| T2SPIR | 0.5/0.4 | 42.673 ± 10.937 | +0.443 [-1.734, +3.003] | 0.25/0.3 scale,threshold, 0.25/0.3 scale,threshold, 0.25/0.3 scale,threshold, 0.25/0.3 scale,threshold, 0.25/0.3 scale,threshold | 0.25/0.3 scale,threshold | 0 | 0.5/0.4 |

Adoption requires ≥2.0 points improvement, lower 99% bound above zero and fewer than three fold choices differing from the all-20 setting. Only dense base at 448 is exported. CT 0.40 was on the Round 9 grid edge. This was its first bracketed test. No grids were extended. MRI averages the four patient-pooled organ IoUs equally.

| MRI sequence | Organ | OOF IoU ± SD | OOF Dice ± SD |
|---|---|---:|---:|
| T1DUAL | liver | 59.996 ± 12.687 | 74.201 ± 10.591 |
| T1DUAL | right_kidney | 34.646 ± 16.056 | 49.347 ± 18.822 |
| T1DUAL | left_kidney | 34.458 ± 15.173 | 49.538 ± 16.165 |
| T1DUAL | spleen | 24.095 ± 15.259 | 36.523 ± 19.875 |
| T1DUAL | Four-organ mean | 38.299 ± 7.877 | 52.402 ± 9.560 |
| T2SPIR | liver | 64.425 ± 16.285 | 76.789 ± 16.962 |
| T2SPIR | right_kidney | 28.039 ± 17.743 | 40.967 ± 21.664 |
| T2SPIR | left_kidney | 28.743 ± 16.814 | 42.180 ± 20.105 |
| T2SPIR | spleen | 49.485 ± 18.251 | 63.946 ± 19.827 |
| T2SPIR | Four-organ mean | 42.673 ± 10.937 | 55.971 ± 12.759 |

## Grid scores

Original arms use in-sample means across the 20 patients. P grid objectives below use only each fit’s 16 training patients. Raw pooled counts and IoU/Dice for every patient, organ, fit and cell are in native_patient_scores.csv. The actual held-out rows with fold and selected setting are in oof_patient_scores.csv.

| Sequence | Arm | Scale/τ | Patient-mean IoU | Patient-mean Dice |
|---|---|---|---:|---:|
| CT | base | 1/0.5 | 80.589 | 89.235 |
| CT | base | 1/0.4 | 83.534 | 91.015 |
| CT | base | 1/0.3 | 84.409 | 91.531 |
| CT | base | 1/0.25 | 83.889 | 91.223 |
| CT | base | 1/0.2 | 82.580 | 90.442 |
| CT | base | 1/0.15 | 79.710 | 88.683 |
| CT | shift | 1/0.5 | 82.173 | 90.198 |
| CT | shift | 1/0.4 | 84.842 | 91.786 |
| CT | shift | 1/0.3 | 86.093 | 92.513 |
| CT | shift | 1/0.25 | 86.017 | 92.466 |
| CT | shift | 1/0.2 | 85.318 | 92.057 |
| CT | shift | 1/0.15 | 83.365 | 90.902 |
| CT | B12 | 1/0.5 | 78.812 | 88.122 |
| CT | B12 | 1/0.4 | 83.505 | 90.994 |
| CT | B12 | 1/0.3 | 85.602 | 92.231 |
| CT | B12 | 1/0.25 | 85.238 | 92.019 |
| CT | B12 | 1/0.2 | 83.601 | 91.053 |
| CT | B12 | 1/0.15 | 80.186 | 88.981 |
| CT | V12 | 1/0.5 | 82.031 | 90.113 |
| CT | V12 | 1/0.4 | 84.806 | 91.767 |
| CT | V12 | 1/0.3 | 85.022 | 91.892 |
| CT | V12 | 1/0.25 | 83.809 | 91.175 |
| CT | V12 | 1/0.2 | 81.615 | 89.855 |
| CT | V12 | 1/0.15 | 78.002 | 87.611 |
| T1DUAL | base | 0.25/0.3 | 21.810 | 31.532 |
| T1DUAL | base | 0.25/0.4 | 9.178 | 14.326 |
| T1DUAL | base | 0.25/0.5 | 3.346 | 5.824 |
| T1DUAL | base | 0.25/0.6 | 0.499 | 0.954 |
| T1DUAL | base | 0.5/0.3 | 38.299 | 52.402 |
| T1DUAL | base | 0.5/0.4 | 34.274 | 47.170 |
| T1DUAL | base | 0.5/0.5 | 25.971 | 37.062 |
| T1DUAL | base | 0.5/0.6 | 17.083 | 25.667 |
| T1DUAL | base | 1/0.3 | 29.762 | 41.061 |
| T1DUAL | base | 1/0.4 | 32.365 | 44.653 |
| T1DUAL | base | 1/0.5 | 33.042 | 45.733 |
| T1DUAL | base | 1/0.6 | 29.510 | 41.695 |
| T1DUAL | base | 2/0.3 | 26.429 | 36.691 |
| T1DUAL | base | 2/0.4 | 28.990 | 39.698 |
| T1DUAL | base | 2/0.5 | 28.930 | 39.836 |
| T1DUAL | base | 2/0.6 | 26.688 | 37.586 |
| T2SPIR | base | 0.25/0.3 | 42.673 | 55.971 |
| T2SPIR | base | 0.25/0.4 | 27.993 | 38.402 |
| T2SPIR | base | 0.25/0.5 | 12.072 | 17.910 |
| T2SPIR | base | 0.25/0.6 | 3.717 | 6.322 |
| T2SPIR | base | 0.5/0.3 | 36.174 | 50.164 |
| T2SPIR | base | 0.5/0.4 | 42.230 | 56.363 |
| T2SPIR | base | 0.5/0.5 | 39.539 | 52.261 |
| T2SPIR | base | 0.5/0.6 | 32.876 | 44.087 |
| T2SPIR | base | 1/0.3 | 20.043 | 27.870 |
| T2SPIR | base | 1/0.4 | 25.341 | 34.617 |
| T2SPIR | base | 1/0.5 | 31.272 | 42.419 |
| T2SPIR | base | 1/0.6 | 35.882 | 48.048 |
| T2SPIR | base | 2/0.3 | 18.448 | 25.746 |
| T2SPIR | base | 2/0.4 | 21.378 | 28.966 |
| T2SPIR | base | 2/0.5 | 24.166 | 32.180 |
| T2SPIR | base | 2/0.6 | 26.318 | 34.751 |

| CT prototype arm | Training fold complement | τ .50 | .40 | .30 | .25 | .20 | .15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P-B12 | 1 | 81.524 | 82.618 | 80.012 | 78.703 | 75.361 | 78.719 | 74.014 | 77.049 | 76.366 | 80.969 | 80.232 | 78.546 | 78.509 | 77.083 | 77.879 | 77.869 |
| P-B12 | 2 | 82.587 | 80.489 | 79.642 | 76.308 | 79.357 | 75.175 | 79.769 | 77.650 | 77.489 | 81.209 | 77.765 | 79.242 | 78.835 | 77.714 | 78.150 | 78.465 |
| P-B12 | 3 | 81.392 | 82.445 | 80.401 | 79.799 | 79.087 | 74.600 | 79.876 | 77.266 | 76.856 | 82.066 | 81.306 | 80.582 | 77.437 | 78.393 | 79.059 | 77.430 |
| P-B12 | 4 | 81.917 | 82.880 | 80.256 | 79.441 | 76.322 | 74.575 | 79.758 | 80.767 | 81.052 | 80.577 | 77.651 | 78.637 | 79.049 | 78.766 | 78.188 | 77.900 |
| P-B12 | 5 | 81.836 | 76.112 | 79.030 | 79.538 | 77.501 | 77.012 | 80.390 | 80.984 | 80.333 | 77.366 | 78.263 | 78.864 | 78.504 | 77.186 | 78.051 | 77.815 |
| P-V12 | 1 | 82.208 | 83.414 | 80.691 | 78.295 | 76.401 | 78.965 | 76.664 | 78.162 | 78.143 | 82.198 | 79.248 | 79.921 | 78.286 | 78.869 | 77.952 | 78.417 |
| P-V12 | 2 | 83.386 | 80.703 | 78.514 | 76.608 | 79.041 | 76.687 | 79.599 | 78.290 | 78.249 | 80.780 | 76.993 | 78.996 | 78.259 | 78.831 | 77.908 | 78.475 |
| P-V12 | 3 | 79.763 | 80.975 | 79.009 | 76.780 | 76.735 | 74.964 | 79.155 | 74.937 | 75.204 | 80.023 | 81.269 | 77.805 | 73.923 | 74.564 | 77.997 | 77.629 |
| P-V12 | 4 | 79.959 | 81.062 | 79.265 | 77.036 | 72.917 | 75.341 | 79.216 | 80.288 | 81.386 | 77.998 | 74.213 | 74.319 | 78.134 | 77.676 | 77.437 | 76.432 |
| P-V12 | 5 | 82.286 | 76.447 | 78.954 | 79.537 | 78.156 | 78.169 | 80.591 | 82.092 | 79.228 | 76.830 | 78.578 | 79.905 | 78.163 | 78.720 | 77.908 | 78.361 |

## Label use and integrity

Filesystem flags confirmed 32/32 pending masks local before opening any. All 26,838 sealed prediction and evidence files verified. All 3,333 scoring masks matched the archived SHA-256 values. Stage A had zero mask opens. The user reports making these files available offline through Drive. The earlier maintenance receipt separately records task-initiated Drive download requests with zero content opens.

Stage B opened each mask once for integrity and once for scoring. Scoring reads were CT 2341, T1 500 and T2 492. Historical CT validation patients 5, 6, 8 and 30 were explicitly opened for nested CV (5: 95 slices, 6: 82 slices, 8: 98 slices, 30: 197 slices). Every open is listed by patient, slice, path and purpose in mask_integrity_opens.jsonl and mask_score_opens.jsonl. See LABEL_USE_LEDGER.json.

The final audit independently recalculated all 280 held-out organ rows from pooled counts. The largest absolute difference from the previously scored original arms was 0 percentage points. No predictions were generated in Stage B. The earlier EAGLE closure and historical CT access ledger are linked through FINAL_MANIFEST.json.

## UNVERIFIED

External generalization, independent remote backup, and unlogged historical label use remain unverified. The matched comparisons cannot separate prototype readout from fold-local teacher fitting. All data here are development data. External data stayed locked.

Updated freeze in FROZEN_V32.md.

Final evidence manifest SHA-256: 8ee600cccc53230ab32d930618aa0aa3203475f8c326b177e9b8e45938f6a623
