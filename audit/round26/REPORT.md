# Round 26 | shared-K, head-off AMOS development

The selected common **K is 48**. The final liver threshold is **0.1** and spleen threshold is **0.3**. All scores below cover 128 AMOS development cases, every native axial slice, five outer folds. Cases have equal weight after pooling voxels within case. The frozen configuration is optimistic: the same development labels selected K and both common thresholds and scored that configuration. Locked TEST was never opened.

## Per-K procedures and spleen diagnostics
| K | method | organ | cases | IoU | Dice |
|---|---|---|---|---|---|
| 32 | hard L1 | spleen | 128 | 41.049 | 56.831 |
| 32 | hard N-dense | spleen | 128 | 41.049 | 56.831 |
| 32 | procedure L3 | liver | 128 | 77.380 | 86.982 |
| 32 | procedure L3 | spleen | 128 | 53.426 | 66.791 |
| 48 | hard L1 | spleen | 128 | 52.010 | 67.319 |
| 48 | hard N-dense | spleen | 128 | 52.010 | 67.319 |
| 48 | procedure L3 | liver | 128 | 74.208 | 84.706 |
| 48 | procedure L3 | spleen | 128 | 72.205 | 82.495 |
| 64 | hard L1 | spleen | 128 | 51.603 | 67.090 |
| 64 | hard N-dense | spleen | 128 | 51.603 | 67.090 |
| 64 | procedure L3 | liver | 128 | 65.922 | 78.583 |
| 64 | procedure L3 | spleen | 128 | 72.981 | 83.134 |
| 96 | hard L1 | spleen | 128 | 51.951 | 67.420 |
| 96 | hard N-dense | spleen | 128 | 51.951 | 67.420 |
| 96 | procedure L3 | liver | 128 | 56.120 | 70.392 |
| 96 | procedure L3 | spleen | 128 | 73.465 | 83.644 |

F1 thresholds were selected on outer-training cases (every third slice). L1 assigns a training-selected subset; hard N-dense names one cluster; L3 applies soft cluster membership, native F1, then B1. PROCEDURE_THRESHOLDS.csv records all 40 thresholds and edge flags. Fold procedures at fixed K are the out-of-fold comparison. Selecting the winning row adds development selection bias. All ten K48 centre comparisons and all 1280 hard maps passed bitwise parity.

## Frozen configuration and folds
| organ | cases | threshold | IoU | Dice |
|---|---|---|---|---|
| liver | 128 | 0.100 | 74.208 | 84.706 |
| spleen | 128 | 0.300 | 72.303 | 82.570 |

| fold | organ | cases | IoU | Dice |
|---|---|---|---|---|
| 0 | liver | 26 | 77.689 | 87.232 |
| 0 | spleen | 26 | 76.322 | 86.232 |
| 1 | liver | 26 | 73.869 | 84.596 |
| 1 | spleen | 26 | 70.813 | 81.785 |
| 2 | liver | 25 | 71.339 | 82.322 |
| 2 | spleen | 25 | 73.571 | 83.960 |
| 3 | liver | 25 | 73.093 | 84.122 |
| 3 | spleen | 25 | 75.649 | 85.169 |
| 4 | liver | 26 | 74.896 | 85.143 |
| 4 | spleen | 26 | 65.338 | 75.857 |

Fold-calibrated procedure at the same K*:

| fold | organ | cases | threshold | IoU | Dice |
|---|---|---|---|---|---|
| 0 | liver | 26 | 0.100 | 77.689 | 87.232 |
| 0 | spleen | 26 | 0.250 | 75.837 | 85.862 |
| 1 | liver | 26 | 0.100 | 73.869 | 84.596 |
| 1 | spleen | 26 | 0.300 | 70.813 | 81.785 |
| 2 | liver | 25 | 0.100 | 71.339 | 82.322 |
| 2 | spleen | 25 | 0.300 | 73.571 | 83.960 |
| 3 | liver | 25 | 0.100 | 73.093 | 84.122 |
| 3 | spleen | 25 | 0.300 | 75.649 | 85.169 |
| 4 | liver | 26 | 0.100 | 74.896 | 85.143 |
| 4 | spleen | 26 | 0.300 | 65.338 | 75.857 |

K edge: False. K* is interior to the grid. Threshold edge flags: {'liver': True, 'spleen': False}. All seven common operating points per organ are recorded in THRESHOLD_GRID.csv.

## Cost of a common K and paired liver comparisons
| organ | contrast | iou_diff | iou_low | iou_high | dice_diff | dice_low | dice_high |
|---|---|---|---|---|---|---|---|
| liver | procedure K32 minus K48 | 3.172 | 1.868 | 4.545 | 2.277 | 1.274 | 3.434 |
| liver | procedure K48 minus K48 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| liver | procedure K64 minus K48 | -8.286 | -9.586 | -7.024 | -6.123 | -7.419 | -5.008 |
| liver | procedure K96 minus K48 | -18.087 | -20.585 | -15.717 | -14.314 | -16.623 | -12.140 |
| liver | procedure K* minus R25 per-organ | -2.338 | -3.498 | -1.285 | -1.698 | -2.726 | -0.865 |
| liver | procedure K* minus R20 B1 | -6.550 | -8.914 | -4.192 | -4.409 | -6.311 | -2.607 |
| liver | procedure K* minus procedure K48 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| liver | frozen minus R25 per-organ | -2.338 | -3.498 | -1.285 | -1.698 | -2.726 | -0.865 |
| liver | frozen minus R20 B1 | -6.550 | -8.914 | -4.192 | -4.409 | -6.311 | -2.607 |
| liver | frozen minus procedure K48 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| spleen | procedure K32 minus K48 | -18.779 | -23.551 | -14.143 | -15.704 | -20.231 | -11.485 |
| spleen | procedure K48 minus K48 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| spleen | procedure K64 minus K48 | 0.776 | 0.068 | 1.505 | 0.639 | 0.079 | 1.250 |
| spleen | procedure K96 minus K48 | 1.260 | -0.761 | 3.430 | 1.149 | -0.808 | 3.564 |
| spleen | procedure K* minus R25 per-organ | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| spleen | procedure K* minus R20 B1 | 12.242 | 8.777 | 15.780 | 9.400 | 6.130 | 12.943 |
| spleen | procedure K* minus procedure K48 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| spleen | frozen minus R25 per-organ | 0.099 | -0.208 | 0.442 | 0.075 | -0.144 | 0.323 |
| spleen | frozen minus R20 B1 | 12.341 | 8.940 | 15.871 | 9.475 | 6.181 | 12.991 |
| spleen | frozen minus procedure K48 | 0.099 | -0.208 | 0.442 | 0.075 | -0.144 | 0.323 |
| liver | R16 minus R25 W | 1.255 | 0.377 | 2.180 | 0.830 | 0.221 | 1.483 |
| liver | R16 minus R20 B1 | -2.957 | -4.546 | -1.559 | -1.881 | -3.087 | -0.849 |
| liver | R25 W minus R20 B1 | -4.212 | -5.957 | -2.443 | -2.711 | -4.002 | -1.421 |

Signed differences are first method minus second, in percentage points, with paired 99% percentile intervals from 10000 resamples of the same cases, seed 20261112. The comparisons with R20 include the change in pipeline as well as K. Freeze-selection uncertainty is outside these descriptive intervals.

## Prior-round assemblies (comparisons only)
| liver | spleen | liver_IoU | spleen_IoU |
|---|---|---|---|
| Round16 K-means | Round26 spleen | 77.800 | 72.303 |
| Round25 W | Round25 spleen | 76.545 | 72.205 |
| R20 B1 | Round26 spleen | 80.758 | 72.303 |

| Setting | R16 liver | R25 W liver |
|---|---|---|
| K and selection | 8/12/16, joint organ criterion | 16/32/48, liver-only training L1 |
| HU window | −150 to 250 fixed by amendment | same |
| Naming | N3 agreement | N-dense cluster name |
| F1 threshold | outer-training selection | outer-training selection |
| Scope and cleanup | whole-frame, all-slice OOF, sealed F1 | whole-frame, all-slice OOF, F1 plus largest 3D component |

These jointly changing settings preclude a single-factor explanation of the liver difference.

## Fixed-configuration spleen errors
| case | fold | iou | dice |
|---|---|---|---|
| amos_0064 | 4 | 0.000 | 0.000 |
| amos_0192 | 4 | 5.400 | 10.247 |
| amos_0281 | 1 | 18.490 | 31.209 |
| amos_0225 | 3 | 26.253 | 41.587 |
| amos_0132 | 2 | 27.055 | 42.588 |

Cases below 40% IoU (6): amos_0059, amos_0064, amos_0132, amos_0192, amos_0225, amos_0281. Empty-reference slices received 251,393 false-positive pixels across 79 affected slices. amos_0085 had 40,940 of 208,195 spleen voxels outside the ROI (19.664%).

| error | 0_to_3mm | over3_to_6mm | over6mm | total |
|---|---|---|---|---|
| FP | 652792 | 283952 | 997896 | 1934640 |
| FN | 2168881 | 464715 | 348126 | 2981722 |

Bands use native spacing and the 6-connected reference voxel contour. FN beyond 6 mm are interior and FP beyond 6 mm are outside. Individual case counts are retained under anatomy/.

## Specification for a future refit
If separately authorized, fit whole-frame and ROI K-means separately at the single K=48 on the 128 development images using the same body-patch sampling, seed 20261111 and imported Lloyd/temperature procedure; name whole-frame liver and ROI spleen with frozen N-dense as above and use the fixed thresholds 0.1 and 0.3, respectively, with sealed F1/B1. No all-128 fit was performed.

## Integrity and unverified items
Actual DEV label-member opens: 1408. LABEL_USE_LEDGER.json lists cases, folds, stage and role. TEST features, TEST labels, and MRI opens were zero. External generalization, the impact of selecting K and thresholds on an independent cohort, and mechanisms behind the historical liver difference are unverified. MANIFEST.sha256 contains the integrity digest for MANIFEST.json.
