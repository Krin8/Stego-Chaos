# Round 20 — EXPLORATORY AMOS DEVELOPMENT

Declared pseudo-label probe outcome: neither frame passes. No all-slice probe inference, deployment or neural training was started.

For completeness, the same numerical conditions are also tabulated for the cleanup families below; this does not select or adopt a pipeline.

| Cleanup | Spleen gain ≥3 | CI lower >0 | Improved ≥80 | Liver retained |
|---|---|---|---|---|
| B1 | True | True | True | True |
| B2 | True | True | True | True |
| B3 | True | True | True | True |

Label-free inference with label-assisted development choices. Native-frame patient-pooled IoU/Dice, mean ± sample SD across 128 DEV cases. No TEST or MRI data, no neural training, no pipeline changes. Every table states its slice scope. All differences are IoU percentage points; paired patient bootstrap uses 10,000 resamples, seed 20261112 and 99% intervals. These exploratory intervals do not correct for repeated development or multiple comparisons.

## All-slice cleanup (held-out fold scores)

| Arm | Organ | IoU ± SD | Dice ± SD | Δ vs R19 [99% CI] | Improved /128 | Liver retention |
|---|---|---|---|---|---|---|
| B1 | liver | 80.76 ± 7.95 | 89.11 ± 5.53 | +0.53 [+0.28, +0.84] | 90 | True |
| B2 | liver | 80.74 ± 7.92 | 89.10 ± 5.51 | +0.50 [+0.26, +0.82] | 83 | True |
| B3 | liver | 80.80 ± 8.00 | 89.14 ± 5.58 | +0.57 [+0.33, +0.88] | 98 | True |
| B1 | spleen | 59.96 ± 17.87 | 73.09 ± 17.27 | +3.84 [+2.15, +5.46] | 113 | None |
| B2 | spleen | 59.96 ± 17.87 | 73.09 ± 17.27 | +3.83 [+2.14, +5.45] | 113 | None |
| B3 | spleen | 59.89 ± 17.75 | 73.07 ± 17.14 | +3.77 [+2.12, +5.37] | 108 | None |

| Reference | Organ | IoU ± SD | Dice ± SD |
|---|---|---|---|
| Round19 | liver | 80.23 ± 8.38 | 88.76 ± 5.93 |
| Round19 | spleen | 56.12 ± 16.15 | 70.42 ± 14.47 |

B1: largest 26-connected component. B2: evidence gating then B1. B3: B2 then 3D closing. Settings selected separately per organ on outer-training cases only. Full settings, per-case and per-fold values are in ALL_CLEANUP_SETTINGS.csv, PER_CASE.csv, PER_FOLD.csv and CLEANUP_SELECTIONS.json. Lower r, max-soft evidence, then smaller radius break ties. Edge settings are flagged, never extended.

| Arm | Organ | Fold | Selected | Edge |
|---|---|---|---|---|
| B1 | liver | 0 | B1 | False |
| B1 | liver | 1 | B1 | False |
| B1 | liver | 2 | B1 | False |
| B1 | liver | 3 | B1 | False |
| B1 | liver | 4 | B1 | False |
| B2 | liver | 0 | B2_soft_0.5 | True |
| B2 | liver | 1 | B2_soft_0.5 | True |
| B2 | liver | 2 | B2_soft_0.5 | True |
| B2 | liver | 3 | B2_soft_0.5 | True |
| B2 | liver | 4 | B2_soft_0.5 | True |
| B3 | liver | 0 | B3_soft_0.5_1 | True |
| B3 | liver | 1 | B3_soft_0.5_1 | True |
| B3 | liver | 2 | B3_soft_0.5_1 | True |
| B3 | liver | 3 | B3_soft_0.5_1 | True |
| B3 | liver | 4 | B3_soft_0.5_1 | True |
| B1 | spleen | 0 | B1 | False |
| B1 | spleen | 1 | B1 | False |
| B1 | spleen | 2 | B1 | False |
| B1 | spleen | 3 | B1 | False |
| B1 | spleen | 4 | B1 | False |
| B2 | spleen | 0 | B2_soft_0.5 | True |
| B2 | spleen | 1 | B2_soft_0.5 | True |
| B2 | spleen | 2 | B2_soft_0.5 | True |
| B2 | spleen | 3 | B2_soft_0.5 | True |
| B2 | spleen | 4 | B2_soft_0.5 | True |
| B3 | spleen | 0 | B3_soft_0.5_1 | True |
| B3 | spleen | 1 | B3_soft_0.5_1 | True |
| B3 | spleen | 2 | B3_soft_0.5_1 | True |
| B3 | spleen | 3 | B3_soft_0.5_1 | True |
| B3 | spleen | 4 | B3_soft_0.5_0 | True |

| Arm/organ | FP on empty GT slices | Empty GT slices with FP | Outside-z FP / all FP |
|---|---|---|---|
| B1_liver | 761448 | 101 | 565960/9628872 |
| B2_liver | 745017 | 87 | 549529/9607317 |
| B3_liver | 776996 | 87 | 571957/10066862 |
| B1_spleen | 693599 | 291 | 691097/4896046 |
| B2_spleen | 693599 | 291 | 691097/4895749 |
| B3_spleen | 724648 | 291 | 722035/5227702 |

## Part 0 — completed paired comparisons

| Scope / contrast | IoU Δ [99% CI] | Dice Δ [99% CI] |
|---|---|---|
| all_slice_liver_R19_minus_R16 | +2.43 [+0.97, +4.04] | +1.53 [+0.44, +2.75] |
| sampled_liver_R19_minus_R18 | +0.59 [+0.37, +0.83] | +0.39 [+0.23, +0.57] |
| sampled_spleen_R19_minus_R18 | +0.36 [-0.35, +1.07] | +0.35 [-0.29, +1.02] |

Sampled comparison uses Round19 saved selection-scope counts, not a substitution of all-slice metrics. Historical counts are logged as derived-label reads. All-slice Round16 liver was rescored against the same DEV labels, after verifying its mask hashes.

## Part A — oracle z-gating, all slices (NOT deployable)

| Organ | GT range margin | IoU ± SD | Dice ± SD | Δ vs R19 [99% CI] |
|---|---|---|---|---|
| liver | 0 | 81.02 ± 7.21 | 89.32 ± 4.94 | +0.79 [+0.39, +1.35] |
| liver | 2 | 80.93 ± 7.44 | 89.25 ± 5.12 | +0.69 [+0.35, +1.16] |
| spleen | 0 | 62.63 ± 13.56 | 76.13 ± 10.87 | +6.51 [+4.86, +8.42] |
| spleen | 2 | 61.55 ± 14.28 | 75.18 ± 11.63 | +5.42 [+3.96, +7.10] |

## Part D — pseudo-label logistic probes, every third slice

| Frame | Organ | Probe IoU ± SD | Dice ± SD | Teacher IoU ± SD | Δ [99% CI] | Improved /128 | Teacher agreement IoU |
|---|---|---|---|---|---|---|---|
| base | liver | 77.71 ± 8.05 | 87.19 ± 5.98 | 80.04 ± 8.48 | -2.34 [-3.04, -1.63] | 26 | 86.61 |
| base | spleen | 52.84 ± 14.04 | 67.95 ± 13.22 | 56.06 ± 16.72 | -3.23 [-4.58, -1.79] | 33 | 68.65 |
| roi | liver | 6.47 ± 2.55 | 12.06 ± 4.41 | 80.04 ± 8.48 | -73.57 [-75.57, -71.08] | 0 | 5.18 |
| roi | spleen | 55.94 ± 15.43 | 70.35 ± 14.28 | 56.06 ± 16.72 | -0.12 [-2.42, +2.24] | 55 | 60.35 |

| Frame | Declared pass |
|---|---|
| base | False |
| roi | False |

Fit targets were only Round19 pseudo-masks; threshold selection maximized agreement with those masks on training cases. Ground truth was used only for held-out scoring. Frozen B12 caches were hash-verified; L2 logistic C=1 and fixed optimization settings were used. Models, iterations, threshold selections and prediction hashes are retained. No all-slice probe inference or deployment was performed.

Teacher settings identical across folds: True. Teachers are label-free in fitting but not in development: their scale/thresholds used DEV labels. Additionally, a training case’s stored OOF teacher may have been calibrated using the current probe fold’s held-out labels. This inherited cross-fold calibration dependence means these probe estimates are exploratory, not a fully independent nested test.

Round17 supervised spleen ceilings (every-third scope) were approximately 67.8% whole-frame and 72.5% ROI; they used GT for fitting and are descriptive diagnostic context, not competing deployable methods.

## Part C — failure anatomy, all slices

| Case | Organ | IoU | Dominant error | FP share | GT mm³ | Out-of-range FP | In-range FP | In-range FN |
|---|---|---|---|---|---|---|---|---|
| amos_0063 | liver | 45.00 | FP | 91.4% | 1177877.8 | 44811 | 344574 | 36678 |
| amos_0063 | spleen | 26.74 | FP | 94.3% | 160090.9 | 88466 | 28618 | 7048 |
| amos_0064 | spleen | 21.35 | FP | 96.7% | 14514.5 | 12952 | 2147 | 509 |
| amos_0075 | spleen | 31.58 | FP | 81.0% | 49246.0 | 10229 | 9793 | 4695 |
| amos_0111 | liver | 51.42 | FP | 90.1% | 1234544.7 | 168453 | 145817 | 34573 |
| amos_0111 | spleen | 15.62 | FP | 98.0% | 150324.8 | 180934 | 53283 | 4898 |
| amos_0132 | spleen | 25.81 | FN | 14.5% | 115957.3 | 2784 | 232 | 17852 |
| amos_0152 | spleen | 38.70 | FP | 57.9% | 55557.0 | 5970 | 4019 | 7273 |
| amos_0154 | spleen | 19.57 | FP | 88.6% | 170563.2 | 90113 | 48119 | 17811 |
| amos_0158 | spleen | 33.00 | FP | 83.1% | 263927.1 | 65287 | 43440 | 22102 |
| amos_0167 | spleen | 12.99 | FP | 81.4% | 15933.3 | 11576 | 1054 | 2893 |
| amos_0184 | spleen | 33.38 | FP | 91.6% | 172743.4 | 68984 | 10184 | 7224 |
| amos_0188 | spleen | 26.67 | FP | 90.6% | 98094.6 | 41540 | 21946 | 6590 |
| amos_0192 | spleen | 25.63 | FP | 57.4% | 55327.6 | 4304 | 9158 | 10007 |
| amos_0204 | spleen | 39.98 | FN | 16.2% | 189189.5 | 122 | 23384 | 121663 |
| amos_0212 | spleen | 26.02 | FP | 76.9% | 194910.7 | 37560 | 396011 | 129986 |
| amos_0218 | spleen | 39.76 | FN | 44.8% | 184177.3 | 23133 | 24524 | 58738 |
| amos_0225 | liver | 53.51 | FP | 95.9% | 702980.9 | 219307 | 667726 | 38169 |
| amos_0225 | spleen | 24.21 | FP | 98.7% | 83817.9 | 228928 | 161760 | 5126 |
| amos_0242 | liver | 41.48 | FP | 92.6% | 1040661.5 | 324050 | 1147989 | 118014 |
| amos_0242 | spleen | 36.87 | FP | 99.4% | 195411.3 | 139890 | 253591 | 2491 |
| amos_0281 | spleen | 37.50 | FN | 24.8% | 112510.7 | 3261 | 28453 | 96197 |
| amos_0284 | spleen | 34.25 | FP | 74.0% | 91005.4 | 28774 | 70682 | 34988 |
| amos_0293 | spleen | 39.68 | FP | 93.3% | 233931.6 | 15026 | 322630 | 24139 |
| amos_0349 | liver | 50.20 | FP | 68.0% | 1392573.1 | 32028 | 256717 | 135621 |

The fixed cases were the 20 spleen cases below 40 IoU and the five worst liver cases. No exclusions. Detailed FP overlap with stomach, left kidney, pancreas and other classes is in FAILURE_ANATOMY.csv. AMOS has no colon class, so colon-specific overlap is UNVERIFIED. Volumes are reported numerically; no post-hoc tiny-volume cutoff was introduced.

[Eight-case contact sheet](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/CONTACT_SHEET.png)

![Diagnostic spleen overlays](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/amos_0064.png)

![Diagnostic spleen overlays](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/amos_0111.png)

![Diagnostic spleen overlays](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/amos_0132.png)

![Diagnostic spleen overlays](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/amos_0154.png)

![Diagnostic spleen overlays](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/amos_0167.png)

![Diagnostic spleen overlays](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/amos_0192.png)

![Diagnostic spleen overlays](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/amos_0212.png)

![Diagnostic spleen overlays](/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/audit/round20/figures/amos_0225.png)

## Label-use ledger

| Item | Count |
|---|---|
| StageA_ground_truth_opens | 0 |
| probe_fit_GT_opens | 0 |
| probe_threshold_selection_GT_opens | 0 |
| DEV_archive_label_opens | 128 |
| DEV_derived_label_opens | 128 |
| DEV_derived_counts_reads | 128 |
| unique_DEV_cases | 128 |
| TEST | 0 |
| MRI | 0 |
| details | LABEL_ACCESS.jsonl |

## Runtime, seals and limitations

Round19 teacher manifest: `0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58`. Cleanup manifest: `974d274a42d3b2e69039ac72d6c76131101ac9a48af91d893d2f9f7ba250ef72`. Probe manifest: `e68379bb685e2df33f7eb32530cce9133b18c5a15508fae4b309912c8d6bc22b`. Final manifest hash is recorded in MANIFEST.sha256 (REPORT.md is included in that manifest, avoiding a self-referential hash).

Runtime measurements and projections: CLEANUP_TIMING.json, PROBE_TIMING.json, PROBE_READOUT_TIMING.json, SCORING_TIMING.json. FREE_SPACE.jsonl records checks before units and writes; the stop floor was 15 GiB.

UNVERIFIED: true patient identity beyond metadata grouping; external generalization; causal anatomical interpretation of error associations; colon-specific FP overlap (no annotation ID). Spleen/liver volume is based on header geometry, not independently measured. The inherited teacher-calibration dependence prevents a claim of fully nested independent probe performance. No method or frozen setting was adopted in this round.

All per-case outputs and hash-bound artifacts remain available. Stop here; any further inference, deployment or training needs a new instruction.

## Recorded teacher calibration (label-assisted)

| Fold | Shared scale | Liver threshold | Spleen threshold |
|---|---|---|---|
| 0 | 0.35 | 0.2 | 0.3 |
| 1 | 0.35 | 0.2 | 0.3 |
| 2 | 0.35 | 0.2 | 0.3 |
| 3 | 0.35 | 0.2 | 0.3 |
| 4 | 0.35 | 0.2 | 0.3 |

Failure-volume descriptive summary (fixed failure subsets only):

| Organ | Cases | FP-dominated | Absent GT | GT volume Q1 / median / Q3 (mm³) |
|---|---|---|---|---|
| liver | 5 | 5 | 0 | 1040661.5 / 1177877.8 / 1234544.7 |
| spleen | 20 | 16 | 0 | 76752.7 / 133141.1 / 185430.4 |

ROI probe predictions are zero outside the fixed patient-left/posterior ROI. Its liver retention result includes that geometric restriction; it is not a whole-liver feature ceiling. No substitution of the whole-frame liver result into the ROI arm was made.

## Probe optimization checks (pseudo-labels only)

| Frame | Fold | Organ | Fitting patches | Iterations | Converged | Fit seconds |
|---|---|---|---|---|---|---|
| base | 0 | liver | 1088802 | 38 | True | 6.48 |
| base | 0 | spleen | 1031066 | 49 | True | 7.60 |
| base | 1 | liver | 1160207 | 48 | True | 11.86 |
| base | 1 | spleen | 1099305 | 35 | True | 8.44 |
| base | 2 | liver | 1125976 | 74 | True | 11.77 |
| base | 2 | spleen | 1067224 | 40 | True | 7.79 |
| base | 3 | liver | 1130373 | 50 | True | 8.68 |
| base | 3 | spleen | 1070808 | 47 | True | 7.02 |
| base | 4 | liver | 1167802 | 55 | True | 8.97 |
| base | 4 | spleen | 1106797 | 49 | True | 8.52 |
| roi | 0 | liver | 1035685 | 53 | True | 6.42 |
| roi | 0 | spleen | 1074231 | 105 | True | 11.87 |
| roi | 1 | liver | 1104150 | 54 | True | 8.93 |
| roi | 1 | spleen | 1144878 | 142 | True | 18.18 |
| roi | 2 | liver | 1071698 | 43 | True | 7.43 |
| roi | 2 | spleen | 1112229 | 104 | True | 13.40 |
| roi | 3 | liver | 1075796 | 54 | True | 8.05 |
| roi | 3 | spleen | 1113553 | 90 | True | 11.68 |
| roi | 4 | liver | 1111151 | 64 | True | 8.58 |
| roi | 4 | spleen | 1152861 | 121 | True | 16.31 |
