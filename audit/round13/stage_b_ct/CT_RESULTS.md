# Round 13 — external CT results; MRI deferred

**Label-free inference with label-assisted development choices. External, single run.** No trained STEGO/EAGLE head is used in any arm. All five arms were frozen before external inference, and all are reported; no external result selected a parameter or arm.

Forty locked AMOS CT cases, 6,476 axial slices, native 512×512 scoring. Primary includes every slice. Secondary uses the label-defined first-to-last liver-bearing slice range, inclusive with zero-mm margin. Values below are percentage points. TP/FP/FN are pooled within each patient before equal-patient averaging; SD is sample SD (ddof=1).

## Primary: all axial slices

| Arm | Frozen method | Liver IoU mean ± SD [min–max] | Liver Dice mean ± SD [min–max] | IoU mean 95% CI | Dice mean 95% CI |
|---|---|---|---|---|---|
| A1 | P-B12 prototypes, threshold 0.20 | 78.382 ± 7.213 [50.860–86.689] | 87.684 ± 5.014 [67.427–92.870] | [76.037, 80.391] | [86.044, 89.052] |
| A2 | V3.2 dense base, scale 1 / threshold 0.40 | 75.127 ± 9.334 [46.473–84.393] | 85.447 ± 6.743 [63.456–91.536] | [72.108, 77.801] | [83.259, 87.368] |
| A3 | V3.1 ensemble shift, scale 1 / threshold 0.40 | 76.205 ± 9.473 [47.111–85.207] | 86.141 ± 6.781 [64.048–92.012] | [73.153, 78.922] | [83.932, 88.065] |
| A4 | B12 K8 + N3 + F1, threshold 0.30 | 79.231 ± 7.620 [51.056–87.334] | 88.195 ± 5.247 [67.599–93.239] | [76.774, 81.337] | [86.495, 89.621] |
| A5 | V3.1 ensemble shift, scale 1 / threshold 0.30 | 77.938 ± 10.389 [43.059–87.083] | 87.175 ± 7.514 [60.197–93.095] | [74.539, 80.871] | [84.711, 89.279] |

Producer for all scores: `run_ct.py`; machine-readable values: `SUMMARY.json`, `per_patient.csv`, `per_slice.csv`, and `cases/<case>.json`. Labels are used only for scoring and the separately reported secondary z-range.

## Paired differences

Patient-level joint percentile bootstrap, 10,000 resamples, fixed seed 20261104. No multiplicity correction. Intervals concern these case IDs; independent-patient identity is not verified.

| Contrast | Primary ΔIoU [95% CI] | Primary ΔDice [95% CI] | Secondary ΔIoU [95% CI] | Secondary ΔDice [95% CI] |
|---|---|---|---|---|
| A1 minus A5 | 0.443 [-1.166, 2.319] | 0.509 [-0.661, 1.910] | 0.162 [-1.297, 1.868] | 0.235 [-0.748, 1.418] |
| A2 minus A5 | -2.811 [-3.437, -2.151] | -1.727 [-2.169, -1.252] | -3.543 [-4.091, -2.947] | -2.199 [-2.588, -1.786] |

## Secondary: label-defined liver-bearing z-range

Includes empty slices between the first and last liver-bearing slices. This removes predictions outside that range, so it is not the primary deployment estimate.

| Arm | Cases | Liver IoU mean ± SD [min–max] | Liver Dice mean ± SD [min–max] |
|---|---:|---|---|
| A1 | 40 | 79.453 ± 7.255 [52.431–87.081] | 88.354 ± 4.976 [68.793–93.094] |
| A2 | 40 | 75.748 ± 8.458 [49.612–84.406] | 85.920 ± 5.995 [66.321–91.544] |
| A3 | 40 | 76.729 ± 8.680 [50.059–85.226] | 86.540 ± 6.109 [66.719–92.024] |
| A4 | 40 | 79.560 ± 7.468 [52.790–87.482] | 88.410 ± 5.099 [69.102–93.323] |
| A5 | 40 | 79.291 ± 9.312 [47.805–87.136] | 88.119 ± 6.537 [64.686–93.126] |

## Empty-organ slices and abstentions

4,400 slices have no labeled liver. Cases with absent liver: none. Absent annotated organ plus empty prediction scores 1; absent organ plus any prediction scores 0. Missing/unannotated organs would be NA, not background.

| Arm | FP pixels on empty-GT slices | Mean FP pixels / empty-GT slice | Empty-GT slices with any FP | Empty-prediction volumes |
|---|---:|---:|---:|---:|
| A1 | 678,326 | 154.165 | 208 | 0 |
| A2 | 577,412 | 131.230 | 256 | 0 |
| A3 | 511,068 | 116.152 | 226 | 0 |
| A4 | 326,386 | 74.179 | 121 | 0 |
| A5 | 923,988 | 209.997 | 499 | 0 |

Frozen CHAOS naming: N1=6, N2=6, N3=6. Liver prototype index=8. Naming abstentions: A1 0/40; A4 0/40. No external relabeling or matching was performed. Evidence: `NAMING_VERIFICATION.json` and hash-bound `../chaos_all20/prototype_fit.json`.

## Per-patient primary scores

Each cell is liver IoU / Dice (%), pooled across all native pixels of that patient.

| Case | Slices | A1 | A2 | A3 | A4 | A5 |
|---|---:|---|---|---|---|---|
| amos_0278 | 232 | 79.834 / 88.786 | 81.823 / 90.003 | 83.028 / 90.727 | 84.021 / 91.317 | 83.866 / 91.225 |
| amos_0203 | 236 | 74.154 / 85.159 | 76.884 / 86.931 | 78.751 / 88.112 | 80.158 / 88.986 | 76.982 / 86.994 |
| amos_0307 | 251 | 84.831 / 91.793 | 82.545 / 90.438 | 84.352 / 91.512 | 87.334 / 93.239 | 84.099 / 91.363 |
| amos_0098 | 97 | 79.891 / 88.821 | 68.558 / 81.347 | 70.024 / 82.370 | 76.302 / 86.558 | 72.500 / 84.058 |
| amos_0289 | 219 | 82.108 / 90.175 | 81.950 / 90.079 | 83.109 / 90.775 | 83.373 / 90.932 | 84.797 / 91.773 |
| amos_0230 | 202 | 79.552 / 88.612 | 77.314 / 87.206 | 78.679 / 88.067 | 81.024 / 89.518 | 81.116 / 89.573 |
| amos_0321 | 192 | 85.186 / 92.000 | 81.116 / 89.574 | 83.294 / 90.886 | 83.678 / 91.114 | 85.117 / 91.960 |
| amos_0352 | 88 | 84.442 / 91.565 | 80.965 / 89.482 | 82.316 / 90.300 | 82.573 / 90.455 | 84.065 / 91.343 |
| amos_0018 | 104 | 76.291 / 86.551 | 76.974 / 86.989 | 78.048 / 87.670 | 80.149 / 88.981 | 81.277 / 89.672 |
| amos_0025 | 81 | 78.917 / 88.216 | 78.562 / 87.994 | 78.514 / 87.964 | 80.382 / 89.124 | 79.398 / 88.516 |
| amos_0035 | 93 | 63.484 / 77.664 | 57.373 / 72.914 | 58.135 / 73.526 | 60.907 / 75.705 | 63.801 / 77.900 |
| amos_0237 | 294 | 80.048 / 88.919 | 78.818 / 88.154 | 80.641 / 89.283 | 81.432 / 89.766 | 84.971 / 91.875 |
| amos_0233 | 307 | 84.148 / 91.392 | 81.592 / 89.863 | 83.079 / 90.758 | 84.463 / 91.577 | 83.999 / 91.304 |
| amos_0212 | 215 | 74.812 / 85.591 | 75.383 / 85.964 | 76.687 / 86.805 | 76.930 / 86.961 | 77.823 / 87.529 |
| amos_0170 | 124 | 77.945 / 87.606 | 75.696 / 86.167 | 76.668 / 86.793 | 78.980 / 88.256 | 80.312 / 89.081 |
| amos_0273 | 244 | 84.386 / 91.532 | 82.521 / 90.424 | 82.058 / 90.145 | 87.088 / 93.099 | 86.385 / 92.695 |
| amos_0190 | 133 | 80.754 / 89.352 | 80.965 / 89.482 | 82.328 / 90.308 | 79.339 / 88.479 | 81.938 / 90.072 |
| amos_0325 | 207 | 83.450 / 90.978 | 79.573 / 88.624 | 80.329 / 89.091 | 85.292 / 92.062 | 83.859 / 91.221 |
| amos_0344 | 279 | 86.689 / 92.870 | 83.913 / 91.253 | 84.819 / 91.786 | 85.942 / 92.439 | 86.096 / 92.529 |
| amos_0353 | 217 | 81.586 / 89.859 | 83.002 / 90.712 | 83.694 / 91.123 | 85.697 / 92.297 | 87.083 / 93.095 |
| amos_0071 | 135 | 81.112 / 89.571 | 73.022 / 84.408 | 74.232 / 85.211 | 79.913 / 88.835 | 77.623 / 87.402 |
| amos_0215 | 222 | 76.631 / 86.770 | 77.676 / 87.435 | 79.932 / 88.847 | 78.053 / 87.674 | 83.352 / 90.920 |
| amos_0023 | 86 | 75.313 / 85.918 | 67.886 / 80.872 | 68.116 / 81.034 | 72.055 / 83.758 | 71.169 / 83.156 |
| amos_0223 | 206 | 85.884 / 92.406 | 84.393 / 91.536 | 85.207 / 92.012 | 86.102 / 92.532 | 85.348 / 92.095 |
| amos_0159 | 133 | 81.823 / 90.003 | 79.821 / 88.778 | 81.004 / 89.505 | 80.574 / 89.242 | 83.035 / 90.731 |
| amos_0174 | 132 | 81.498 / 89.806 | 81.970 / 90.092 | 82.123 / 90.184 | 83.894 / 91.242 | 84.587 / 91.650 |
| amos_0155 | 131 | 73.031 / 84.414 | 58.597 / 73.894 | 60.568 / 75.442 | 74.402 / 85.323 | 59.455 / 74.573 |
| amos_0038 | 126 | 78.610 / 88.024 | 78.341 / 87.855 | 78.782 / 88.132 | 79.672 / 88.686 | 80.990 / 89.497 |
| amos_0064 | 89 | 78.095 / 87.701 | 77.130 / 87.088 | 78.652 / 88.050 | 79.457 / 88.553 | 78.897 / 88.204 |
| amos_0084 | 84 | 77.713 / 87.459 | 69.509 / 82.012 | 71.073 / 83.091 | 75.694 / 86.166 | 74.711 / 85.525 |
| amos_0152 | 79 | 74.476 / 85.371 | 70.238 / 82.517 | 71.184 / 83.167 | 72.696 / 84.190 | 75.193 / 85.840 |
| amos_0073 | 91 | 81.232 / 89.644 | 76.632 / 86.770 | 77.016 / 87.016 | 81.086 / 89.555 | 78.522 / 87.969 |
| amos_0086 | 80 | 84.598 / 91.656 | 76.395 / 86.618 | 76.862 / 86.918 | 81.485 / 89.798 | 80.439 / 89.159 |
| amos_0027 | 124 | 77.033 / 87.027 | 78.995 / 88.265 | 80.889 / 89.435 | 82.922 / 90.663 | 81.343 / 89.712 |
| amos_0225 | 214 | 75.542 / 86.067 | 54.629 / 70.658 | 55.456 / 71.346 | 76.184 / 86.482 | 51.743 / 68.198 |
| amos_0349 | 100 | 50.860 / 67.427 | 50.215 / 66.857 | 50.051 / 66.712 | 51.056 / 67.599 | 49.466 / 66.191 |
| amos_0281 | 205 | 80.113 / 88.959 | 77.530 / 87.343 | 78.100 / 87.703 | 80.783 / 89.370 | 81.802 / 89.990 |
| amos_0063 | 112 | 56.722 / 72.385 | 46.473 / 63.456 | 47.111 / 64.048 | 57.967 / 73.391 | 43.059 / 60.197 |
| amos_0323 | 221 | 81.196 / 89.622 | 80.405 / 89.138 | 82.454 / 90.383 | 86.226 / 92.604 | 84.025 / 91.319 |
| amos_0094 | 91 | 81.272 / 89.669 | 79.692 / 88.699 | 80.843 / 89.407 | 83.969 / 91.286 | 83.283 / 90.879 |

## Per-patient secondary scores

Each cell is liver IoU / Dice (%) within the label-defined range only. Canonical slice ranges and mean-slice diagnostic metrics are in `cases/` and `per_patient.csv`.

| Case | A1 | A2 | A3 | A4 | A5 |
|---|---|---|---|---|---|
| amos_0278 | 84.061 / 91.340 | 82.270 / 90.272 | 83.304 / 90.892 | 84.992 / 91.887 | 84.969 / 91.874 |
| amos_0203 | 74.658 / 85.490 | 79.146 / 88.359 | 80.322 / 89.087 | 80.158 / 88.986 | 82.083 / 90.160 |
| amos_0307 | 87.081 / 93.094 | 82.563 / 90.449 | 84.352 / 91.512 | 87.482 / 93.323 | 84.101 / 91.364 |
| amos_0098 | 80.243 / 89.038 | 68.686 / 81.436 | 70.131 / 82.444 | 76.302 / 86.558 | 74.040 / 85.084 |
| amos_0289 | 83.837 / 91.208 | 81.950 / 90.079 | 83.109 / 90.775 | 83.708 / 91.131 | 84.797 / 91.773 |
| amos_0230 | 79.722 / 88.717 | 77.662 / 87.427 | 79.037 / 88.291 | 81.024 / 89.518 | 82.478 / 90.398 |
| amos_0321 | 85.186 / 92.000 | 81.210 / 89.631 | 83.294 / 90.886 | 83.678 / 91.114 | 85.150 / 91.979 |
| amos_0352 | 84.442 / 91.565 | 81.057 / 89.538 | 82.489 / 90.404 | 82.573 / 90.455 | 85.006 / 91.895 |
| amos_0018 | 76.755 / 86.849 | 77.040 / 87.031 | 78.149 / 87.734 | 80.167 / 88.992 | 82.028 / 90.127 |
| amos_0025 | 79.341 / 88.481 | 78.824 / 88.158 | 79.264 / 88.433 | 80.382 / 89.124 | 81.942 / 90.075 |
| amos_0035 | 63.484 / 77.664 | 57.373 / 72.914 | 58.135 / 73.526 | 60.907 / 75.705 | 64.158 / 78.166 |
| amos_0237 | 80.048 / 88.919 | 78.818 / 88.154 | 80.641 / 89.283 | 81.432 / 89.766 | 85.127 / 91.966 |
| amos_0233 | 84.515 / 91.608 | 81.610 / 89.874 | 83.082 / 90.759 | 84.463 / 91.577 | 84.083 / 91.353 |
| amos_0212 | 74.980 / 85.701 | 75.476 / 86.024 | 76.805 / 86.881 | 76.943 / 86.969 | 78.132 / 87.724 |
| amos_0170 | 79.194 / 88.389 | 75.696 / 86.167 | 76.668 / 86.793 | 78.980 / 88.256 | 80.315 / 89.083 |
| amos_0273 | 84.939 / 91.856 | 82.539 / 90.435 | 82.058 / 90.145 | 87.101 / 93.106 | 86.620 / 92.830 |
| amos_0190 | 80.754 / 89.352 | 81.139 / 89.587 | 82.438 / 90.374 | 79.339 / 88.479 | 83.757 / 91.161 |
| amos_0325 | 83.518 / 91.019 | 79.573 / 88.624 | 80.329 / 89.091 | 85.292 / 92.062 | 83.859 / 91.221 |
| amos_0344 | 86.689 / 92.870 | 83.948 / 91.274 | 84.831 / 91.793 | 85.942 / 92.439 | 86.911 / 92.997 |
| amos_0353 | 83.223 / 90.843 | 83.005 / 90.714 | 83.694 / 91.123 | 86.126 / 92.546 | 87.136 / 93.126 |
| amos_0071 | 82.020 / 90.122 | 73.023 / 84.408 | 74.280 / 85.242 | 79.913 / 88.835 | 77.893 / 87.573 |
| amos_0215 | 76.631 / 86.770 | 77.692 / 87.446 | 79.932 / 88.847 | 78.053 / 87.674 | 83.353 / 90.921 |
| amos_0023 | 75.375 / 85.959 | 67.929 / 80.902 | 68.150 / 81.059 | 72.105 / 83.792 | 71.313 / 83.255 |
| amos_0223 | 86.900 / 92.991 | 84.406 / 91.544 | 85.226 / 92.024 | 86.336 / 92.667 | 86.049 / 92.501 |
| amos_0159 | 82.180 / 90.219 | 80.399 / 89.135 | 81.337 / 89.708 | 80.625 / 89.274 | 84.488 / 91.592 |
| amos_0174 | 82.919 / 90.662 | 81.970 / 90.092 | 82.123 / 90.184 | 83.960 / 91.281 | 84.587 / 91.650 |
| amos_0155 | 75.228 / 85.863 | 64.759 / 78.611 | 65.821 / 79.388 | 75.676 / 86.154 | 67.221 / 80.398 |
| amos_0038 | 78.610 / 88.024 | 78.559 / 87.992 | 78.782 / 88.132 | 80.016 / 88.899 | 82.940 / 90.675 |
| amos_0064 | 78.095 / 87.701 | 77.616 / 87.398 | 78.956 / 88.241 | 79.457 / 88.553 | 80.878 / 89.428 |
| amos_0084 | 78.213 / 87.775 | 69.623 / 82.091 | 71.146 / 83.140 | 75.749 / 86.201 | 75.705 / 86.173 |
| amos_0152 | 76.154 / 86.463 | 70.238 / 82.517 | 71.184 / 83.167 | 72.696 / 84.190 | 75.193 / 85.840 |
| amos_0073 | 82.226 / 90.246 | 77.164 / 87.110 | 77.377 / 87.246 | 81.429 / 89.764 | 81.752 / 89.960 |
| amos_0086 | 84.598 / 91.656 | 76.417 / 86.632 | 76.862 / 86.918 | 81.485 / 89.798 | 80.439 / 89.159 |
| amos_0027 | 84.649 / 91.686 | 80.036 / 88.911 | 81.447 / 89.775 | 83.850 / 91.215 | 84.446 / 91.567 |
| amos_0225 | 81.554 / 89.840 | 60.809 / 75.629 | 61.111 / 75.862 | 81.384 / 89.737 | 58.827 / 74.076 |
| amos_0349 | 52.431 / 68.793 | 52.104 / 68.511 | 51.683 / 68.146 | 52.790 / 69.102 | 51.237 / 67.758 |
| amos_0281 | 80.113 / 88.959 | 77.530 / 87.343 | 78.100 / 87.703 | 80.783 / 89.370 | 81.802 / 89.990 |
| amos_0063 | 57.485 / 73.004 | 49.612 / 66.321 | 50.059 / 66.719 | 58.369 / 73.712 | 47.805 / 64.686 |
| amos_0323 | 84.780 / 91.763 | 80.407 / 89.139 | 82.454 / 90.383 | 86.776 / 92.920 | 84.025 / 91.319 |
| amos_0094 | 81.272 / 89.669 | 80.052 / 88.921 | 80.984 / 89.493 | 83.969 / 91.286 | 84.990 / 91.886 |

## Verification and label-use ledger

- All 137,303 Stage A output hashes and the frozen declarations/source hashes verified before external labels (`PREFLIGHT.json`). Prediction hash was rechecked on each CT prediction load.
- 63 synthetic metric/orientation tests passed, plus synthetic packed-prediction/ZIP roundtrip and guards blocking a second label open and any MRI label member (`SYNTHETIC_TESTS.json`, `synthetic_io/RESULT.json`).
- Two independent count implementations agreed exactly on all 32,380 slice/arm pairs: canonical boolean operations versus native-axis integer confusion histograms with independent nibabel orientation conversion. No count or pooled-metric discrepancy.
- Dataset documentation maps liver to ID 6. All labels were checked for integer IDs, geometry, scaling and affine compatibility. Known other IDs are liver-negative. Evidence: `DATASET_DOCUMENTATION.json`, `label_receipts/`.
- Stage A external label opens: 0. Stage B CT: exactly 40 unique label members opened, hashed from those same bytes and decoded once each; 26 public train and 14 public validation cases. In-memory labels were shared by the two scorers.
- **MRI Stage B deferred by the user. MRI external label opens, decodes, hashes and scores: 0.** All sealed MRI predictions remain unmodified and unscored.
- No new predictions, training, fitting, parameter changes, arm selection, network access or external data downloads in Stage B. No bug or scorer disagreement encountered.
- Every member/patient/purpose/timestamp appears in `label_access.jsonl`; each member digest and geometry in `label_receipts/`; summary in `LABEL_USE_LEDGER.json`.

Stage A global seal SHA-256: `80ae9f6001af556f09c4187494b1ed28dc9d607aa86b224c6c147133890f4f48`.
Frozen declaration SHA-256: `3bf5673705b9153869af77dca1577b505a3a547fde32161be2dd6f8b8da800b0`.
Frozen contract SHA-256: `e22fe491c9529b107141862619e5741562aa7310ac6334db18106eaaf4adc72a`.
CT-only amendment SHA-256: `704dad35d31cfe08b6aa5dac0d2a06e8b3843b6744547974d0c972dd930110f5`.
Final Stage B manifest: `MANIFEST.json`; digest in `MANIFEST.sha256` (written after this report).

## UNVERIFIED and limitations

- AMOS case IDs are treated as patient units; independent patient identities are not established by the available metadata. Bootstrap interpretation depends on patient independence.
- This fixed random sample covers 40 eligible, labeled native-512 AMOS CT volumes, not all AMOS CT geometry, unlabeled cases, or another cohort. Completeness of organ annotation is assumed from public documentation; patient-level missing-organ annotation is not independently established.
- All CHAOS development patients informed earlier choices, including thresholds and morphology. No external-derived tuning was performed here. Differences from CHAOS metrics are not a matched-cohort comparison.
- Clinical usefulness and reliability on other acquisition protocols/cohorts remain unverified. No pass/fail threshold or pipeline adoption decision was declared.
- MRI performance is unmeasured here because the user deferred Stage B. Prior planned sequence-unknown stress-test inference remains sealed.
- Licence statements conflict; the previously declared restrictive attribution/non-commercial/share-alike assumption remains, with no redistribution of data or masks planned. Resolved licence status remains unverified.
