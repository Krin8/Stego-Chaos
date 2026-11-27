# Round 25 per-organ AMOS CT development results

All scoring tables cover all native slices, 128 cases, five out-of-fold groups; means weight cases equally after pooling pixels within case. Scores and differences are percentages and percentage points. Selection used every third slice on the other folds. No head, new fits, prompts changes or new inference. N-dense names clusters using frozen prompt scores, and organ-specific threshold selection used other development cases' labels.

## Independent W liver and R spleen

| organ | cases | IoU | IoU_SD | Dice | Dice_SD | empty_FP | empty_FP_slices |
|---|---|---|---|---|---|---|---|
| liver | 128 | 76.545 | 8.861 | 86.403 | 6.269 | 195463 | 24 |
| spleen | 128 | 72.205 | 16.428 | 82.495 | 14.707 | 261982 | 86 |

## Organ-specific selections (training scope every third slice)

| fold | organ | arm | K | threshold | K_edge | threshold_edge |
|---|---|---|---|---|---|---|
| 0 | liver | W | 16 | 0.200 | True | False |
| 0 | spleen | R | 48 | 0.250 | True | False |
| 1 | liver | W | 16 | 0.200 | True | False |
| 1 | spleen | R | 48 | 0.300 | True | False |
| 2 | liver | W | 16 | 0.200 | True | False |
| 2 | spleen | R | 48 | 0.300 | True | False |
| 3 | liver | W | 48 | 0.100 | True | True |
| 3 | spleen | R | 48 | 0.300 | True | False |
| 4 | liver | W | 16 | 0.200 | True | False |
| 4 | spleen | R | 48 | 0.300 | True | False |

All 420 training-fold grid scores were stored. All 256 primary case/organ outputs already had matching held-out L3 scores. Both masks are retained independently. Of 20,186 native slices, the predictions collectively share 67,091 voxels across 12 cases. See ROI_OVERLAP.csv for each case.

## Paired contrasts

99% paired patient bootstrap, 10,000 draws, seed 20261112. Bounds apply to paired differences. Identical spleen selection to Round 24 R yields an exact zero contrast.

| organ | reference | iou_delta | iou_low | iou_high | dice_delta | dice_low | dice_high |
|---|---|---|---|---|---|---|---|
| liver | Round16 | -1.255 | -2.180 | -0.377 | -0.830 | -1.483 | -0.221 |
| liver | Round20 B1 | -4.212 | -5.957 | -2.443 | -2.711 | -4.002 | -1.421 |
| liver | Round24 W | 1.912 | 0.922 | 3.000 | 1.389 | 0.593 | 2.357 |
| liver | Round24 R | 69.115 | 66.657 | 71.376 | 72.809 | 70.549 | 74.982 |
| spleen | Round16 | 69.524 | 65.310 | 73.169 | 77.548 | 73.389 | 81.048 |
| spleen | Round20 B1 | 12.242 | 8.777 | 15.780 | 9.400 | 6.130 | 12.943 |
| spleen | Round24 W | 44.914 | 39.453 | 50.139 | 45.819 | 39.115 | 52.304 |
| spleen | Round24 R | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Per-fold results

| organ | fold | cases | IoU | IoU_SD | Dice | Dice_SD | empty_FP | empty_FP_slices |
|---|---|---|---|---|---|---|---|---|
| liver | 0 | 26 | 79.313 | 7.397 | 88.258 | 5.187 | 33609 | 7 |
| liver | 1 | 26 | 77.772 | 6.778 | 87.330 | 4.543 | 0 | 0 |
| liver | 2 | 25 | 74.135 | 11.992 | 84.571 | 8.723 | 17508 | 4 |
| liver | 3 | 25 | 73.093 | 9.125 | 84.122 | 6.590 | 0 | 0 |
| liver | 4 | 26 | 78.188 | 7.083 | 87.576 | 4.791 | 144346 | 13 |
| spleen | 0 | 26 | 75.837 | 10.381 | 85.862 | 6.987 | 28927 | 14 |
| spleen | 1 | 26 | 70.813 | 15.494 | 81.785 | 13.091 | 4906 | 11 |
| spleen | 2 | 25 | 73.571 | 13.718 | 83.960 | 10.829 | 24511 | 5 |
| spleen | 3 | 25 | 75.649 | 14.887 | 85.169 | 11.980 | 199874 | 49 |
| spleen | 4 | 26 | 65.338 | 23.478 | 75.857 | 23.681 | 3764 | 7 |

## Secondary liver naming

| name | scope | cases | IoU | IoU_SD | Dice | Dice_SD | empty_FP | empty_FP_slices |
|---|---|---|---|---|---|---|---|---|
| N1 | hard L2 | 128 | 53.581 | 23.051 | 66.073 | 24.973 | 388757 | 184 |
| N2 | hard L2 | 128 | 61.368 | 10.204 | 75.532 | 8.444 | 277901 | 145 |
| N2 | F1+B1 | 128 | 76.545 | 8.861 | 86.403 | 6.269 | 195463 | 24 |
| N3 | hard L2 | 128 | 51.726 | 26.622 | 62.710 | 31.574 | 269926 | 137 |
| N3 | F1+B1 | 128 | 62.269 | 31.756 | 69.973 | 35.037 | 195463 | 24 |

N1/N2/N3 hard scores use the same W/K selections. N2 agrees with N-dense throughout. N3 agrees except fold 3, where it abstains. The N3 full-chain row includes empty masks there. The differing N1 hard winner in fold 3 is reported at L2.

## Worst five per organ

| organ | case | fold | IoU |
|---|---|---|---|
| spleen | amos_0064 | 4 | 0.000 |
| spleen | amos_0192 | 4 | 5.400 |
| spleen | amos_0281 | 1 | 18.490 |
| spleen | amos_0225 | 3 | 26.253 |
| spleen | amos_0132 | 2 | 27.055 |
| liver | amos_0197 | 2 | 44.500 |
| liver | amos_0083 | 2 | 46.577 |
| liver | amos_0040 | 3 | 47.639 |
| liver | amos_0349 | 0 | 49.872 |
| liver | amos_0231 | 3 | 53.553 |

All cases below 40% IoU are in BELOW40.csv (6 organ/case rows). PER_CASE.csv includes all case scores and empty-ground-truth-slice false positives.

## Original joint Round 24 selections

| fold | arm | K | organ | L1 | L2_N_dense | L3 | L1 minus L2 |
|---|---|---|---|---|---|---|---|
| 0 | R | 48 | liver | 4.857 | 4.740 | 7.183 | 0.117 |
| 0 | R | 48 | spleen | 51.156 | 51.156 | 75.837 | 0.000 |
| 0 | W | 48 | liver | 60.235 | 58.915 | 77.689 | 1.320 |
| 0 | W | 48 | spleen | 25.829 | 25.829 | 37.351 | 0.000 |
| 1 | R | 48 | liver | 4.130 | 4.130 | 7.267 | 0.000 |
| 1 | R | 48 | spleen | 51.710 | 51.710 | 70.813 | 0.000 |
| 1 | W | 32 | liver | 61.833 | 55.773 | 75.965 | 6.060 |
| 1 | W | 32 | spleen | 23.278 | 23.278 | 29.890 | 0.000 |
| 2 | R | 48 | liver | 5.065 | 4.653 | 7.352 | 0.412 |
| 2 | R | 48 | spleen | 54.569 | 54.569 | 73.571 | 0.000 |
| 2 | W | 48 | liver | 59.857 | 51.971 | 71.339 | 7.886 |
| 2 | W | 48 | spleen | 18.383 | 18.383 | 20.568 | 0.000 |
| 3 | R | 48 | liver | 5.354 | 4.431 | 6.848 | 0.924 |
| 3 | R | 48 | spleen | 54.532 | 54.532 | 75.649 | 0.000 |
| 3 | W | 48 | liver | 65.446 | 49.371 | 73.093 | 16.075 |
| 3 | W | 48 | spleen | 25.537 | 25.537 | 35.174 | 0.000 |
| 4 | R | 48 | liver | 5.163 | 4.992 | 8.476 | 0.171 |
| 4 | R | 48 | spleen | 48.276 | 48.276 | 65.338 | 0.000 |
| 4 | W | 48 | liver | 62.742 | 52.613 | 74.896 | 10.128 |
| 4 | W | 48 | spleen | 17.671 | 17.671 | 13.517 | 0.000 |

## Why the ROI result exceeds the Round 17 hard-cluster result

Round 17 S0d reported 37.58% for K=32: hard nearest assignments, training-label subset, native nearest inversion, every third slice, no F1 or 3D cleanup. Its grid was 8/16/24/32. Round 24 used 16/32/48, chose 48 in every ROI fold, then scored every slice. L3 uses soft distance-based probabilities and N-dense, native inverse resize, guided filter and morphology at a fold-selected threshold, and the largest 3D component. L1 is a ceiling for the hard subset rule only. The stored Round 24 batch-zero bridge below measures the relevant K=32 ceiling under its settings without a new fit.

| K | readout | iou |
|---|---|---|
| 32 | L1 | 41.049 |
| 32 | L2_N_dense | 41.049 |
| 32 | L3 | 53.426 |
| 48 | L1 | 52.010 |
| 48 | L2_N_dense | 52.010 |
| 48 | L3 | 72.205 |

K, centres, slice scope and readout differ across rounds. Only within-K differences in the bridge use the same assignments and cases; the individual contributions of thresholding, smoothing and 3D cleanup are unmeasured.

## Anatomical ROI diagnostic

After canonical axial orientation, increasing x goes toward patient-left (image-right); increasing y goes posteriorly. The body comes from native HU > -500, disk-radius-5 opening, largest 4-connected region and hole fill. The rectangle spans x=0.45–1 and y=0.30–1 of its bounding box, floor lower bounds, exclusive upper bounds. Empty-body fallback uses the full frame. The rectangle is resized to 448 square. We used the stored slice rectangles with verified canonical DEV labels. Across 128 spleen-present cases, median outside fraction 0.000%, quartiles 0.000% and 0.000%, maximum 19.664% (amos_0085); pooled outside 0.845%. Zero-denominator fractions are undefined. ROI_OVERLAP.csv lists every case.

## Trained head minus batch zero, L1 IoU points

| batch | K | liver R | liver W | spleen R | spleen W |
|---|---|---|---|---|---|
| 0 | 16 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | 32 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0 | 48 | 0.000 | 0.000 | 0.000 | 0.000 |
| 100 | 16 | 0.672 | -11.351 | -2.058 | 2.240 |
| 100 | 32 | 0.189 | -0.366 | -13.489 | -1.341 |
| 100 | 48 | -0.035 | 2.116 | -16.071 | -11.434 |
| 200 | 16 | 1.113 | -17.506 | -4.111 | 1.092 |
| 200 | 32 | 0.198 | -4.233 | -19.529 | -2.780 |
| 200 | 48 | 0.059 | -0.980 | -23.297 | -11.402 |
| 300 | 16 | 1.501 | -18.993 | -2.875 | 0.610 |
| 300 | 32 | -0.128 | -10.171 | -15.200 | -2.140 |
| 300 | 48 | -0.288 | -3.549 | -21.110 | -10.530 |
| 500 | 16 | 1.837 | -29.241 | -6.974 | -0.503 |
| 500 | 32 | -0.374 | -19.351 | -18.752 | -2.505 |
| 500 | 48 | -0.348 | -14.811 | -28.187 | -12.417 |
| 1000 | 16 | 1.193 | -40.282 | -7.915 | -0.142 |
| 1000 | 32 | -0.623 | -35.542 | -20.763 | -2.981 |
| 1000 | 48 | -0.644 | -31.740 | -31.484 | -12.727 |

No trained snapshot was selected in any fold. The whole-frame arm showed up to +2.24 matched spleen L1 points in an individual comparison, below the +10 diagnostic. The spleen-region arm was negative throughout the trained snapshots. Single seed.

## Integrity, runtime and label use

The original v2 reference was corrected to v3 before analysis. VERIFIED.json records the Stage A, held-out and report seal hashes. Rechecked 23,040 hard and 23,040 soft maps plus their receipts, naming and selection records, 4,608 all-slice outputs, 128 score records and 256 teacher exports. Projection 1–4 hours, cap 24 hours. Actual elapsed 2.9 min, scratch free 43.87 GiB at report. No training, extraction, new K-means fits, or mask arbitration. Actual label opens: 128 DEV, zero TEST and MRI; each DEV label opened once solely to count spleen voxels outside its ROI. MEMBER_OPENS.jsonl lists physical archive member opens; LABEL_ACCESS_STAGEB.jsonl records decoded headers and hashes. Reused scores and selection use historical DEV labels.

UNVERIFIED: locked-test and external generalization, alternate seeds, and performance after overlap resolution. No mechanism-specific causal attribution between rounds. See MANIFEST.sha256 for the digest of MANIFEST.json, which includes this report.
