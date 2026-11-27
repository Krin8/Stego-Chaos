# Round 22 — exploratory AMOS DEVELOPMENT

Label-free methods with label-assisted development choices. Earlier artifacts are unchanged. Round21 S1–S3 results are INVALID and are not evidence about the hypotheses. No pipeline is adopted or frozen.

## Static diagnosis

# Round21 static diagnosis — S1–S3 INVALID

Source: audit/round21/stageA_b_v2.py, lines39–46. The saved56×56 soft maps describe shifted body-crop tokens. Line39 instead stretches them directly to512×512 with scipy.ndimage.zoom, losing the crop position/size and half-patch coordinate convention. The sealed F1 path (inverse_shift, guided filter, 2D largest component, hole fill, closing) is never called. Component rules operate on thresholded, incorrectly stretched native-sized volumes. S0 merely copies the correct sealed B1 masks (lines37–44), so reproducing S0 scores does not validate the other arms.

S1_1 and S1_2: Gaussian sigma1/2 along z of the wrongly stretched volumes, threshold, largest26-connected component. No sealed F1 chain. S2_0 and S3_0: despite their names, line46 writes the SAME dictionary keys for every sigma iteration. Sigma2 is last, so both outputs use sigma2-smoothed fields. Their unsmoothed outputs are overwritten before saving.

S2 selects highest summed evidence; S3 multiplies it by a full-frame fixed-half prior (line27), not body-bounding-box anatomy. Tie handling at line32 also does not implement the declared secondary unweighted-mass tie rule.

Thus S1_2, S2_0, S3_0 all start from the same sigma2-thresholded field. If their component rules choose the same component, they return identical predictions; their recorded identical metrics are consistent with this overwrite defect, not independent agreement of three methods. Exact component/prediction equality is UNVERIFIED in this static-only step: equal metrics alone cannot prove bitwise identity. No hypothesis conclusion is valid from these tables.

Additional scorer defects: audit/round21/score_b.py loads all128 DEV labels repeatedly across failed launches, does not verify the candidate seal before scoring, reselects a nominal S0 threshold despite identical copied masks, and supplies nearest resizing as a replacement for frozen crop inversion. The label ledger must report actual member opens, not just128 unique cases. PartA and PartC were never completed. Earlier files remain unchanged; Round22 is the corrective record.


## Part A: all native slices

# Part A — exploratory diagnostic, all native slices

| Set | Organ | Cases | B1 IoU % | Component-oracle IoU % | Non-best B1 cases |
|---|---|---:|---:|---:|---:|
| all128 | liver | 128 | 80.7577 | 80.7577 | 0 |
| Round20_failures | liver | 5 | 50.3541 | 50.3541 | 0 |
| all128 | spleen | 128 | 59.9626 | 61.3700 | 4 |
| Round20_failures | spleen | 20 | 29.2551 | 38.2624 | 4 |

Oracle uses GT to pick a component and is not deployable. HU and distance distributions pool voxels; IoU averages patients. Tissue intervals do not partition all HU values. Non-best requires strictly lower IoU; equal-IoU ties are not failures.

| Set/organ | Voxels | Type | Mean HU | Q1 / median / Q3 | Air fraction | Fat fraction | Soft fraction | Bone fraction |
|---|---:|---|---:|---|---:|---:|---:|---:|
| liver_all128 | 90567467 | TP | 77.673 | 57.000 / 72.000 / 96.000 | 0.00000 | 0.00051 | 0.88603 | 0.00227 |
| liver_all128 | 9628872 | FP | 43.386 | 14.000 / 34.000 / 64.000 | 0.00057 | 0.02790 | 0.83705 | 0.00906 |
| liver_Round20_failures | 3337480 | TP | 97.804 | 51.000 / 77.000 / 158.000 | 0.00000 | 0.00027 | 0.69495 | 0.03563 |
| liver_Round20_failures | 2993932 | FP | 21.101 | 8.000 / 16.000 / 27.000 | 0.00000 | 0.00272 | 0.89102 | 0.00655 |
| spleen_all128 | 12796516 | TP | 91.426 | 58.000 / 92.000 / 118.000 | 0.00000 | 0.00200 | 0.76637 | 0.00935 |
| spleen_all128 | 4896046 | FP | 11.338 | 0.000 / 24.000 / 58.000 | 0.02710 | 0.12350 | 0.64475 | 0.02593 |
| spleen_Round20_failures | 1231383 | TP | 79.253 | 46.000 / 63.000 / 93.000 | 0.00000 | 0.00159 | 0.85072 | 0.06370 |
| spleen_Round20_failures | 1912212 | FP | 8.343 | 6.000 / 20.000 / 40.000 | 0.02301 | 0.02933 | 0.79426 | 0.00683 |

| Set/organ | FP inside GT box | Outside ≤10mm | >10–30mm | >30mm |
|---|---:|---:|---:|---:|
| liver_all128 | 8224587 | 730698 | 530096 | 143491 |
| liver_Round20_failures | 1953927 | 486379 | 460102 | 93524 |
| spleen_all128 | 3412185 | 817392 | 478010 | 188459 |
| spleen_Round20_failures | 927105 | 434383 | 367834 | 182890 |


PARITY: {"matching_cases": 128, "total_cases": 128, "label_opens": 0}

CORE_PARITY: {"matching_cases": 128, "total_cases": 128, "label_opens": 0}

## Part B — all native slices

| Arm | Organ | IoU mean ± sample SD (%) | Dice mean ± sample SD (%) | Δ vs B1 [99% CI] (points) | Improved | Empty-slice FP | Outside-z FP |
|---|---|---:|---:|---:|---:|---:|---:|
| S0 | liver | 80.758 ± 7.948 | 89.114 ± 5.526 | +0.000 [+0.000, +0.000] | 0/128 | 761448 | 565960 |
| S0 | spleen | 59.963 ± 17.871 | 73.095 ± 17.267 | +0.000 [+0.000, +0.000] | 0/128 | 693599 | 691097 |
| S1 | liver | 81.356 ± 8.411 | 89.446 ± 5.958 | +0.598 [+0.160, +1.025] | 87/128 | 1007065 | 765800 |
| S1 | spleen | 59.835 ± 17.867 | 72.992 ± 17.278 | -0.127 [-1.068, +0.868] | 70/128 | 1013771 | 1009513 |
| S1_1 | liver | 81.356 ± 8.411 | 89.446 ± 5.958 | +0.598 [+0.160, +1.025] | 87/128 | 1007065 | 765800 |
| S1_1 | spleen | 59.835 ± 17.867 | 72.992 ± 17.278 | -0.127 [-1.068, +0.868] | 70/128 | 1013771 | 1009513 |
| S1_2 | liver | 80.848 ± 7.803 | 89.176 ± 5.469 | +0.090 [-0.252, +0.421] | 70/128 | 889966 | 683275 |
| S1_2 | spleen | 59.035 ± 17.652 | 72.369 ± 17.311 | -0.927 [-2.086, +0.239] | 54/128 | 1185719 | 1179961 |
| S2 | liver | 81.263 ± 8.424 | 89.388 ± 5.979 | +0.506 [+0.079, +0.922] | 85/128 | 994888 | 761540 |
| S2 | spleen | 59.535 ± 17.349 | 72.862 ± 16.772 | -0.428 [-1.202, +0.379] | 20/128 | 806113 | 801792 |
| S3 | liver | 81.263 ± 8.424 | 89.388 ± 5.979 | +0.506 [+0.079, +0.922] | 85/128 | 994888 | 761540 |
| S3 | spleen | 60.090 ± 16.247 | 73.558 ± 15.293 | +0.127 [-1.388, +2.169] | 47/128 | 834451 | 830130 |

S1: advances = **False** (spleen gain -0.127, CI lower -1.068, improved 70/128; liver gain +0.598).

S1_1: advances = **False** (spleen gain -0.127, CI lower -1.068, improved 70/128; liver gain +0.598).

S1_2: advances = **False** (spleen gain -0.927, CI lower -2.086, improved 54/128; liver gain +0.090).

S2: advances = **False** (spleen gain -0.428, CI lower -1.202, improved 20/128; liver gain +0.506).

S3: advances = **False** (spleen gain +0.127, CI lower -1.388, improved 47/128; liver gain +0.506).

Selection and edge flags are in `B_SELECTIONS.json`; every candidate’s scores are in `B_case_metrics/`. No grid was extended.

| Arm | Organ | Fold | n | IoU (%) | Dice (%) |
|---|---|---:|---:|---:|---:|
| S0 | liver | 0 | 26 | 79.670 | 88.290 |
| S0 | liver | 1 | 26 | 81.440 | 89.681 |
| S0 | liver | 2 | 25 | 79.916 | 88.538 |
| S0 | liver | 3 | 25 | 81.553 | 89.659 |
| S0 | liver | 4 | 26 | 81.208 | 89.401 |
| S0 | spleen | 0 | 26 | 60.467 | 74.288 |
| S0 | spleen | 1 | 26 | 63.647 | 76.890 |
| S0 | spleen | 2 | 25 | 57.160 | 70.751 |
| S0 | spleen | 3 | 25 | 63.649 | 76.022 |
| S0 | spleen | 4 | 26 | 54.924 | 67.545 |
| S1 | liver | 0 | 26 | 79.569 | 88.145 |
| S1 | liver | 1 | 26 | 82.201 | 90.152 |
| S1 | liver | 2 | 25 | 80.836 | 89.111 |
| S1 | liver | 3 | 25 | 82.024 | 89.904 |
| S1 | liver | 4 | 26 | 82.155 | 89.923 |
| S1 | spleen | 0 | 26 | 59.844 | 73.710 |
| S1 | spleen | 1 | 26 | 64.228 | 77.242 |
| S1 | spleen | 2 | 25 | 57.082 | 70.535 |
| S1 | spleen | 3 | 25 | 62.106 | 75.107 |
| S1 | spleen | 4 | 26 | 55.900 | 68.353 |
| S1_1 | liver | 0 | 26 | 79.569 | 88.145 |
| S1_1 | liver | 1 | 26 | 82.201 | 90.152 |
| S1_1 | liver | 2 | 25 | 80.836 | 89.111 |
| S1_1 | liver | 3 | 25 | 82.024 | 89.904 |
| S1_1 | liver | 4 | 26 | 82.155 | 89.923 |
| S1_1 | spleen | 0 | 26 | 59.844 | 73.710 |
| S1_1 | spleen | 1 | 26 | 64.228 | 77.242 |
| S1_1 | spleen | 2 | 25 | 57.082 | 70.535 |
| S1_1 | spleen | 3 | 25 | 62.106 | 75.107 |
| S1_1 | spleen | 4 | 26 | 55.900 | 68.353 |
| S1_2 | liver | 0 | 26 | 79.576 | 88.222 |
| S1_2 | liver | 1 | 26 | 81.524 | 89.753 |
| S1_2 | liver | 2 | 25 | 80.499 | 88.908 |
| S1_2 | liver | 3 | 25 | 81.514 | 89.650 |
| S1_2 | liver | 4 | 26 | 81.139 | 89.357 |
| S1_2 | spleen | 0 | 26 | 59.233 | 73.262 |
| S1_2 | spleen | 1 | 26 | 63.768 | 77.083 |
| S1_2 | spleen | 2 | 25 | 56.293 | 69.938 |
| S1_2 | spleen | 3 | 25 | 61.508 | 74.718 |
| S1_2 | spleen | 4 | 26 | 54.363 | 66.843 |
| S2 | liver | 0 | 26 | 79.445 | 88.073 |
| S2 | liver | 1 | 26 | 82.466 | 90.325 |
| S2 | liver | 2 | 25 | 80.637 | 88.964 |
| S2 | liver | 3 | 25 | 81.913 | 89.837 |
| S2 | liver | 4 | 26 | 81.857 | 89.745 |
| S2 | spleen | 0 | 26 | 59.467 | 73.551 |
| S2 | spleen | 1 | 26 | 63.647 | 76.890 |
| S2 | spleen | 2 | 25 | 57.160 | 70.751 |
| S2 | spleen | 3 | 25 | 62.500 | 75.597 |
| S2 | spleen | 4 | 26 | 54.924 | 67.545 |
| S3 | liver | 0 | 26 | 79.445 | 88.073 |
| S3 | liver | 1 | 26 | 82.466 | 90.325 |
| S3 | liver | 2 | 25 | 80.637 | 88.964 |
| S3 | liver | 3 | 25 | 81.913 | 89.837 |
| S3 | liver | 4 | 26 | 81.857 | 89.745 |
| S3 | spleen | 0 | 26 | 59.467 | 73.551 |
| S3 | spleen | 1 | 26 | 63.531 | 76.928 |
| S3 | spleen | 2 | 25 | 60.122 | 74.277 |
| S3 | spleen | 3 | 25 | 62.500 | 75.597 |
| S3 | spleen | 4 | 26 | 54.924 | 67.545 |

Null sanity: S0/B1 per-case IoU matches the independent Part A calculation exactly for all 128 cases and both organs. S0 minus itself is 0 in every fold and bootstrap comparison.

## Part C — every-third native slices; largest 3D component on sampled volume

| Arm | Organ | IoU mean ± sample SD (%) | Dice mean ± sample SD (%) | Δ vs B1 [99% CI] (points) | Improved | Empty-slice FP | Outside-z FP |
|---|---|---:|---:|---:|---:|---:|---:|
| C | liver | 81.226 ± 8.331 | 89.374 ± 5.865 | +0.658 [+0.299, +1.020] | 88/128 | 312710 | 239631 |
| C | spleen | 59.328 ± 17.883 | 72.583 ± 17.300 | -0.752 [-1.939, +0.384] | 48/128 | 367968 | 367968 |
| S0 | liver | 80.568 ± 8.055 | 88.992 ± 5.585 | +0.000 [+0.000, +0.000] | 0/128 | 244981 | 183841 |
| S0 | spleen | 60.080 ± 18.250 | 73.111 ± 17.606 | +0.000 [+0.000, +0.000] | 0/128 | 226071 | 226071 |

C: advances = **False** (spleen gain -0.752, CI lower -1.939, improved 48/128; liver gain +0.658).

Selection and edge flags are in `C_SELECTIONS.json`; every candidate’s scores are in `C_case_metrics/`. No grid was extended.

| Arm | Organ | Fold | n | IoU (%) | Dice (%) |
|---|---|---:|---:|---:|---:|
| C | liver | 0 | 26 | 79.621 | 88.201 |
| C | liver | 1 | 26 | 82.267 | 90.202 |
| C | liver | 2 | 25 | 80.575 | 88.917 |
| C | liver | 3 | 25 | 81.572 | 89.654 |
| C | liver | 4 | 26 | 82.084 | 89.890 |
| C | spleen | 0 | 26 | 59.067 | 72.998 |
| C | spleen | 1 | 26 | 63.719 | 77.041 |
| C | spleen | 2 | 25 | 57.023 | 70.790 |
| C | spleen | 3 | 25 | 61.650 | 74.554 |
| C | spleen | 4 | 26 | 55.183 | 67.541 |
| S0 | liver | 0 | 26 | 79.686 | 88.313 |
| S0 | liver | 1 | 26 | 81.187 | 89.522 |
| S0 | liver | 2 | 25 | 79.692 | 88.380 |
| S0 | liver | 3 | 25 | 81.089 | 89.371 |
| S0 | liver | 4 | 26 | 81.172 | 89.364 |
| S0 | spleen | 0 | 26 | 60.437 | 74.095 |
| S0 | spleen | 1 | 26 | 63.684 | 76.916 |
| S0 | spleen | 2 | 25 | 57.548 | 71.223 |
| S0 | spleen | 3 | 25 | 63.689 | 75.845 |
| S0 | spleen | 4 | 26 | 55.083 | 67.507 |

## Label-use ledger

{
  "raw_DEV_label_member_opens": 384,
  "unique_DEV_cases": 128,
  "by_purpose": {
    "PartA all-slice DEV diagnostics only": 128,
    "B sealed-candidate scoring; outer-training calibration, heldout OOF reporting": 128,
    "C sealed-candidate scoring; outer-training calibration, heldout OOF reporting": 128
  },
  "TEST_label_opens": 0,
  "TEST_features": 0,
  "MRI_opens": 0,
  "image_only_prediction_stage_label_opens": 0
}

Every open is recorded in LABEL_ACCESS.jsonl. DEV labels are used for diagnostics, scoring and outer-training calibration only.

## UNVERIFIED

- External validity and true patient independence.
- The inherited Round19 calibration used DEV labels; subsequent cross-fold comparisons do not erase that development history.
