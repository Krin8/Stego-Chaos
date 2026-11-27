# Round 14 — EXPLORATORY and POST-HOC

No finding here may feed back into a frozen setting. AMOS CT must not be used for tuning. This report describes the existing sealed predictions: no inference, training, new arm, parameter change, or external network access. MRI remains paused and unscored. All 40 CT cases remain in the primary result.

A4 has a small positive primary-policy mean difference over A1 (+0.85 IoU points, post-hoc 95% CI +0.11 to +1.59), but its difference over A5 includes zero. Under the secondary slice policy neither A4 contrast excludes zero. A1 exceeds A3 in both policies. These are additional, uncorrected exploratory contrasts, not original confirmatory comparisons or a new pipeline choice. The three prespecified poor cases lower all-arm means; removing them is reported only as sensitivity. The panels also expose unresolved annotation-coverage/alignment concerns, especially amos_0063; these do not justify changing ground truth or excluding cases.

## Scope, provenance and definitions

Protocol SHA-256: `79ab532950cc8a87f57ea81cb9c1a85cccd6da56adc05c53e7dfa7710c5bbe3b`. Declaration precedes calculations. Input verification: [INPUT_VERIFICATION.json](INPUT_VERIFICATION.json). Final output seal is [MANIFEST.json](MANIFEST.json), with its SHA-256 in [MANIFEST.sha256](MANIFEST.sha256); the sidecar avoids a circular report/manifest hash.

Primary: all axial slices. Secondary: first through last annotated-liver slice inclusive, zero margin; internal empty-GT slices remain included. Scores pool pixels within each patient and then average patients equally; they are not mean-slice scores. IoU and Dice are percentages; differences are percentage points. All score tables use official CT liver labels (ID 6), directly or through sealed Round13 counts.


| Arm | Frozen readout |
| --- | --- |
| A1 | P-B12 medoid prototypes; threshold 0.20 |
| A2 | V3.2 dense V12 base; scale 1, threshold 0.40 |
| A3 | V3.1 dense V12 shift; scale 1, threshold 0.40 |
| A4 | B12 K8 + N3 + F1; threshold 0.30 |
| A5 | V3.1 dense V12 shift; scale 1, threshold 0.30 |


No arm here has a newly trained head. Sources: Round13 frozen declarations and sealed Stage B arm records.

## 1. Additional paired contrasts

Producer: [descriptive.py](descriptive.py) → [contrasts.json](contrasts.json), [paired_case_deltas.csv](paired_case_deltas.csv). The requested A4−A1, A4−A5, A1−A3 contrasts were NOT in the original contrast list. Joint patient bootstrap: 10,000 resamples, seed 20261104, percentile 95% CI, n=40; no multiplicity correction. Wins refer to the first arm in each subtraction.


| Policy | Metric | Contrast | Mean delta | 95% CI | Wins / losses / ties |
| --- | --- | --- | --- | --- | --- |
| primary | iou | A4-A1 | 0.85 | [0.11, 1.59] | 27 / 13 / 0 |
| primary | iou | A4-A5 | 1.29 | [-0.16, 3.07] | 22 / 18 / 0 |
| primary | iou | A1-A3 | 2.18 | [0.78, 3.74] | 26 / 14 / 0 |
| primary | dice | A4-A1 | 0.51 | [0.05, 0.98] | 27 / 13 / 0 |
| primary | dice | A4-A5 | 1.02 | [-0.06, 2.36] | 22 / 18 / 0 |
| primary | dice | A1-A3 | 1.54 | [0.55, 2.66] | 26 / 14 / 0 |
| secondary | iou | A4-A1 | 0.11 | [-0.52, 0.75] | 21 / 19 / 0 |
| secondary | iou | A4-A5 | 0.27 | [-0.98, 1.85] | 16 / 24 / 0 |
| secondary | iou | A1-A3 | 2.72 | [1.43, 4.18] | 31 / 9 / 0 |
| secondary | dice | A4-A1 | 0.06 | [-0.34, 0.46] | 21 / 19 / 0 |
| secondary | dice | A4-A5 | 0.29 | [-0.59, 1.40] | 16 / 24 / 0 |
| secondary | dice | A1-A3 | 1.81 | [0.94, 2.81] | 31 / 9 / 0 |


**primary / iou / A4-A1**

First-arm wins: amos_0278, amos_0203, amos_0307, amos_0289, amos_0230, amos_0018, amos_0025, amos_0237, amos_0233, amos_0212, amos_0170, amos_0273, amos_0325, amos_0353, amos_0215, amos_0223, amos_0174, amos_0155, amos_0038, amos_0064, amos_0027, amos_0225, amos_0349, amos_0281, amos_0063, amos_0323, amos_0094.

Second-arm wins: amos_0098, amos_0321, amos_0352, amos_0035, amos_0190, amos_0344, amos_0071, amos_0023, amos_0159, amos_0084, amos_0152, amos_0073, amos_0086. Ties: none.

**primary / iou / A4-A5**

First-arm wins: amos_0278, amos_0203, amos_0307, amos_0098, amos_0025, amos_0233, amos_0273, amos_0325, amos_0071, amos_0023, amos_0223, amos_0155, amos_0064, amos_0084, amos_0073, amos_0086, amos_0027, amos_0225, amos_0349, amos_0063, amos_0323, amos_0094.

Second-arm wins: amos_0289, amos_0230, amos_0321, amos_0352, amos_0018, amos_0035, amos_0237, amos_0212, amos_0170, amos_0190, amos_0344, amos_0353, amos_0215, amos_0159, amos_0174, amos_0038, amos_0152, amos_0281. Ties: none.

**primary / iou / A1-A3**

First-arm wins: amos_0307, amos_0098, amos_0230, amos_0321, amos_0352, amos_0025, amos_0035, amos_0233, amos_0170, amos_0273, amos_0325, amos_0344, amos_0071, amos_0023, amos_0223, amos_0159, amos_0155, amos_0084, amos_0152, amos_0073, amos_0086, amos_0225, amos_0349, amos_0281, amos_0063, amos_0094.

Second-arm wins: amos_0278, amos_0203, amos_0289, amos_0018, amos_0237, amos_0212, amos_0190, amos_0353, amos_0215, amos_0174, amos_0038, amos_0064, amos_0027, amos_0323. Ties: none.

**primary / dice / A4-A1**

First-arm wins: amos_0278, amos_0203, amos_0307, amos_0289, amos_0230, amos_0018, amos_0025, amos_0237, amos_0233, amos_0212, amos_0170, amos_0273, amos_0325, amos_0353, amos_0215, amos_0223, amos_0174, amos_0155, amos_0038, amos_0064, amos_0027, amos_0225, amos_0349, amos_0281, amos_0063, amos_0323, amos_0094.

Second-arm wins: amos_0098, amos_0321, amos_0352, amos_0035, amos_0190, amos_0344, amos_0071, amos_0023, amos_0159, amos_0084, amos_0152, amos_0073, amos_0086. Ties: none.

**primary / dice / A4-A5**

First-arm wins: amos_0278, amos_0203, amos_0307, amos_0098, amos_0025, amos_0233, amos_0273, amos_0325, amos_0071, amos_0023, amos_0223, amos_0155, amos_0064, amos_0084, amos_0073, amos_0086, amos_0027, amos_0225, amos_0349, amos_0063, amos_0323, amos_0094.

Second-arm wins: amos_0289, amos_0230, amos_0321, amos_0352, amos_0018, amos_0035, amos_0237, amos_0212, amos_0170, amos_0190, amos_0344, amos_0353, amos_0215, amos_0159, amos_0174, amos_0038, amos_0152, amos_0281. Ties: none.

**primary / dice / A1-A3**

First-arm wins: amos_0307, amos_0098, amos_0230, amos_0321, amos_0352, amos_0025, amos_0035, amos_0233, amos_0170, amos_0273, amos_0325, amos_0344, amos_0071, amos_0023, amos_0223, amos_0159, amos_0155, amos_0084, amos_0152, amos_0073, amos_0086, amos_0225, amos_0349, amos_0281, amos_0063, amos_0094.

Second-arm wins: amos_0278, amos_0203, amos_0289, amos_0018, amos_0237, amos_0212, amos_0190, amos_0353, amos_0215, amos_0174, amos_0038, amos_0064, amos_0027, amos_0323. Ties: none.

**secondary / iou / A4-A1**

First-arm wins: amos_0278, amos_0203, amos_0307, amos_0230, amos_0018, amos_0025, amos_0237, amos_0212, amos_0273, amos_0325, amos_0353, amos_0215, amos_0174, amos_0155, amos_0038, amos_0064, amos_0349, amos_0281, amos_0063, amos_0323, amos_0094.

Second-arm wins: amos_0098, amos_0289, amos_0321, amos_0352, amos_0035, amos_0233, amos_0170, amos_0190, amos_0344, amos_0071, amos_0023, amos_0223, amos_0159, amos_0084, amos_0152, amos_0073, amos_0086, amos_0027, amos_0225. Ties: none.

**secondary / iou / A4-A5**

First-arm wins: amos_0278, amos_0307, amos_0098, amos_0233, amos_0273, amos_0325, amos_0071, amos_0023, amos_0223, amos_0155, amos_0084, amos_0086, amos_0225, amos_0349, amos_0063, amos_0323.

Second-arm wins: amos_0203, amos_0289, amos_0230, amos_0321, amos_0352, amos_0018, amos_0025, amos_0035, amos_0237, amos_0212, amos_0170, amos_0190, amos_0344, amos_0353, amos_0215, amos_0159, amos_0174, amos_0038, amos_0064, amos_0152, amos_0073, amos_0027, amos_0281, amos_0094. Ties: none.

**secondary / iou / A1-A3**

First-arm wins: amos_0278, amos_0307, amos_0098, amos_0289, amos_0230, amos_0321, amos_0352, amos_0025, amos_0035, amos_0233, amos_0170, amos_0273, amos_0325, amos_0344, amos_0071, amos_0023, amos_0223, amos_0159, amos_0174, amos_0155, amos_0084, amos_0152, amos_0073, amos_0086, amos_0027, amos_0225, amos_0349, amos_0281, amos_0063, amos_0323, amos_0094.

Second-arm wins: amos_0203, amos_0018, amos_0237, amos_0212, amos_0190, amos_0353, amos_0215, amos_0038, amos_0064. Ties: none.

**secondary / dice / A4-A1**

First-arm wins: amos_0278, amos_0203, amos_0307, amos_0230, amos_0018, amos_0025, amos_0237, amos_0212, amos_0273, amos_0325, amos_0353, amos_0215, amos_0174, amos_0155, amos_0038, amos_0064, amos_0349, amos_0281, amos_0063, amos_0323, amos_0094.

Second-arm wins: amos_0098, amos_0289, amos_0321, amos_0352, amos_0035, amos_0233, amos_0170, amos_0190, amos_0344, amos_0071, amos_0023, amos_0223, amos_0159, amos_0084, amos_0152, amos_0073, amos_0086, amos_0027, amos_0225. Ties: none.

**secondary / dice / A4-A5**

First-arm wins: amos_0278, amos_0307, amos_0098, amos_0233, amos_0273, amos_0325, amos_0071, amos_0023, amos_0223, amos_0155, amos_0084, amos_0086, amos_0225, amos_0349, amos_0063, amos_0323.

Second-arm wins: amos_0203, amos_0289, amos_0230, amos_0321, amos_0352, amos_0018, amos_0025, amos_0035, amos_0237, amos_0212, amos_0170, amos_0190, amos_0344, amos_0353, amos_0215, amos_0159, amos_0174, amos_0038, amos_0064, amos_0152, amos_0073, amos_0027, amos_0281, amos_0094. Ties: none.

**secondary / dice / A1-A3**

First-arm wins: amos_0278, amos_0307, amos_0098, amos_0289, amos_0230, amos_0321, amos_0352, amos_0025, amos_0035, amos_0233, amos_0170, amos_0273, amos_0325, amos_0344, amos_0071, amos_0023, amos_0223, amos_0159, amos_0174, amos_0155, amos_0084, amos_0152, amos_0073, amos_0086, amos_0027, amos_0225, amos_0349, amos_0281, amos_0063, amos_0323, amos_0094.

Second-arm wins: amos_0203, amos_0018, amos_0237, amos_0212, amos_0190, amos_0353, amos_0215, amos_0038, amos_0064. Ties: none.

## 2. Distribution and sensitivity summaries

Producer: descriptive.py → [distributions.json](distributions.json). Linear-interpolated quartiles; 10% trimmed mean removes four cases from each sorted tail (32 retained). The n=37 column excludes exactly amos_0349, amos_0063, amos_0035, as requested before analysis. It is a POST-HOC sensitivity analysis, not a replacement estimate. No other case is removed.

### primary / iou


| Arm | All40 mean | Median | Q1–Q3 | IQR | 10% trimmed mean | Exclude3 mean (37) |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 78.38 | 79.97 | 76.55–81.89 | 5.35 | 79.64 | 80.11 |
| A2 | 75.13 | 78.01 | 74.79–81.00 | 6.21 | 76.95 | 77.05 |
| A3 | 76.21 | 78.77 | 76.06–82.32 | 6.26 | 78.11 | 78.19 |
| A4 | 79.23 | 80.68 | 77.77–83.91 | 6.14 | 80.64 | 81.06 |
| A5 | 77.94 | 81.31 | 77.46–84.03 | 6.57 | 80.28 | 80.03 |


### primary / dice


| Arm | All40 mean | Median | Q1–Q3 | IQR | 10% trimmed mean | Exclude3 mean (37) |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 87.68 | 88.87 | 86.71–90.05 | 3.33 | 88.64 | 88.92 |
| A2 | 85.45 | 87.65 | 85.57–89.50 | 3.93 | 86.88 | 86.88 |
| A3 | 86.14 | 88.12 | 86.40–90.30 | 3.90 | 87.61 | 87.60 |
| A4 | 88.20 | 89.31 | 87.50–91.25 | 3.76 | 89.25 | 89.49 |
| A5 | 87.17 | 89.69 | 87.30–91.32 | 4.02 | 88.98 | 88.72 |


### secondary / iou


| Arm | All40 mean | Median | Q1–Q3 | IQR | 10% trimmed mean | Exclude3 mean (37) |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 79.45 | 81.01 | 77.76–84.16 | 6.40 | 80.76 | 81.21 |
| A2 | 75.75 | 78.69 | 74.86–81.16 | 6.29 | 77.38 | 77.59 |
| A3 | 76.73 | 79.60 | 76.07–82.44 | 6.37 | 78.44 | 78.63 |
| A4 | 79.56 | 80.90 | 78.75–83.96 | 5.21 | 80.95 | 81.36 |
| A5 | 79.29 | 82.71 | 78.07–84.64 | 6.57 | 81.34 | 81.31 |


### secondary / dice


| Arm | All40 mean | Median | Q1–Q3 | IQR | 10% trimmed mean | Exclude3 mean (37) |
| --- | --- | --- | --- | --- | --- | --- |
| A1 | 88.35 | 89.51 | 87.49–91.40 | 3.91 | 89.32 | 89.59 |
| A2 | 85.92 | 88.07 | 85.62–89.60 | 3.98 | 87.17 | 87.27 |
| A3 | 86.54 | 88.64 | 86.41–90.38 | 3.97 | 87.84 | 87.92 |
| A4 | 88.41 | 89.44 | 88.11–91.28 | 3.17 | 89.44 | 89.67 |
| A5 | 88.12 | 90.54 | 87.69–91.68 | 3.99 | 89.64 | 89.57 |


## 3. Image-first failure review

Producer: [images.py](images.py). All six image-only panels were written, hashed and visually reviewed before any Round14 label volume was opened: [IMAGE_ONLY_SEAL.json](IMAGE_ONLY_SEAL.json), [IMAGE_ONLY_REVIEW.md](IMAGE_ONLY_REVIEW.md), [IMAGE_ONLY_REVIEW_SEAL.json](IMAGE_ONLY_REVIEW_SEAL.json). Slice positions are the fixed 40%, 50%, 60% points of the saved label-derived liver z-range; this selection is NOT label-free. No slice was changed after looking at predictions.

The broad native-HU display is fixed at [-1000,1000]; it is not the unknown scanner display window. The other column uses frozen [-150,250]. Analytical masks retain the full native 512×512 canonical geometry. Header dimensions/spacing/scaling below come only from already-read Stage A records. Stored intensity scaling is applied exactly once before HU summaries; no intensity or prediction recalibration. Contrast phase is not supplied by these records and remains UNVERIFIED.


| Case | Native matrix | Spacing mm | Slope / intercept | Total / GT-bearing / span | Mean GT-liver HU |
| --- | --- | --- | --- | --- | --- |
| amos_0349 | 512×512×100 | 0.70312, 0.70312, 5 | 1.0 / -1024.0 | 100 / 35 / 43 | 50.02 |
| amos_0063 | 512×512×112 | 0.782, 0.782, 5 | 1.0 / 0.0 | 112 / 27 / 63 | 81.08 |
| amos_0035 | 512×512×93 | 0.961, 0.961, 5 | 1.0 / 0.0 | 93 / 29 / 29 | 57.97 |
| amos_0225 | 512×512×214 | 0.56445, 0.56445, 2 | 1.0 / -1024.0 | 214 / 57 / 57 | 170.62 |
| amos_0155 | 512×512×131 | 0.866, 0.866, 5 | 1.0 / 0.0 | 131 / 39 / 39 | 104.26 |
| amos_0071 | 512×512×135 | 0.835, 0.835, 5 | 1.0 / 0.0 | 135 / 30 / 30 | 68.34 |


GT-bearing count/span and mean liver HU are label-derived. Producer: images.py → hu_by_case.json; header metadata: descriptive.py → metadata40.json.

### Whole-case primary IoU / Dice


| Case | A1 | A2 | A3 | A4 | A5 |
| --- | --- | --- | --- | --- | --- |
| amos_0349 | 50.86 / 67.43 | 50.21 / 66.86 | 50.05 / 66.71 | 51.06 / 67.60 | 49.47 / 66.19 |
| amos_0063 | 56.72 / 72.39 | 46.47 / 63.46 | 47.11 / 64.05 | 57.97 / 73.39 | 43.06 / 60.20 |
| amos_0035 | 63.48 / 77.66 | 57.37 / 72.91 | 58.13 / 73.53 | 60.91 / 75.70 | 63.80 / 77.90 |
| amos_0225 | 75.54 / 86.07 | 54.63 / 70.66 | 55.46 / 71.35 | 76.18 / 86.48 | 51.74 / 68.20 |
| amos_0155 | 73.03 / 84.41 | 58.60 / 73.89 | 60.57 / 75.44 | 74.40 / 85.32 | 59.45 / 74.57 |
| amos_0071 | 81.11 / 89.57 | 73.02 / 84.41 | 74.23 / 85.21 | 79.91 / 88.84 | 77.62 / 87.40 |


### Whole-case secondary IoU / Dice


| Case | A1 | A2 | A3 | A4 | A5 |
| --- | --- | --- | --- | --- | --- |
| amos_0349 | 52.43 / 68.79 | 52.10 / 68.51 | 51.68 / 68.15 | 52.79 / 69.10 | 51.24 / 67.76 |
| amos_0063 | 57.48 / 73.00 | 49.61 / 66.32 | 50.06 / 66.72 | 58.37 / 73.71 | 47.80 / 64.69 |
| amos_0035 | 63.48 / 77.66 | 57.37 / 72.91 | 58.13 / 73.53 | 60.91 / 75.70 | 64.16 / 78.17 |
| amos_0225 | 81.55 / 89.84 | 60.81 / 75.63 | 61.11 / 75.86 | 81.38 / 89.74 | 58.83 / 74.08 |
| amos_0155 | 75.23 / 85.86 | 64.76 / 78.61 | 65.82 / 79.39 | 75.68 / 86.15 | 67.22 / 80.40 |
| amos_0071 | 82.02 / 90.12 | 73.02 / 84.41 | 74.28 / 85.24 | 79.91 / 88.84 | 77.89 / 87.57 |


### amos_0349

[Image-only montage](figures/amos_0349_image_only.png) · [Prediction/label overlay](figures/amos_0349_overlays.png)

Across the displayed slices, predictions extend laterally/posteriorly beyond the annotated region, with anteromedial annotated portions missed. All three arms show a similar broad discrepancy. Some prediction-only areas look contiguous with liver-like parenchyma in the image. Whether this is incomplete annotation, alignment, or segmentation spill is UNVERIFIED; the official masks and scores are retained.

![amos_0349 sealed A1/A4/A5 overlay](figures/amos_0349_overlays.png)


| Canonical z (0-based) | GT liver pixels | A1 IoU | A4 IoU | A5 IoU |
| --- | --- | --- | --- | --- |
| 62 | 6075 | 45.33 | 42.54 | 38.17 |
| 67 | 8033 | 48.84 | 44.39 | 41.42 |
| 71 | 19728 | 53.21 | 56.18 | 56.76 |


### amos_0063

[Image-only montage](figures/amos_0063_image_only.png) · [Prediction/label overlay](figures/amos_0063_overlays.png)

All three preselected central-range slices have zero annotated liver pixels and nonempty predictions. The saved GT range contains 63 slices, but only 27 have any annotated liver: 36 internal slices are empty. This is a measured coverage discontinuity, not proof of an annotation error. Liver-like tissue is visible on the panels; incomplete annotation, geometry disagreement, and annotation policy remain UNVERIFIED. These slices were not replaced or excluded.

![amos_0063 sealed A1/A4/A5 overlay](figures/amos_0063_overlays.png)


| Canonical z (0-based) | GT liver pixels | A1 IoU | A4 IoU | A5 IoU |
| --- | --- | --- | --- | --- |
| 69 | 0 | 0.00 | 0.00 | 0.00 |
| 76 | 0 | 0.00 | 0.00 | 0.00 |
| 82 | 0 | 0.00 | 0.00 | 0.00 |


### amos_0035

[Image-only montage](figures/amos_0035_image_only.png) · [Prediction/label overlay](figures/amos_0035_overlays.png)

Predictions capture much of the posterior/lateral annotated region but miss a substantial separate anterior/medial annotation component. Some annotated areas appear close to the cardiac/lower-thoracic region. Annotation identity or alignment cannot be established from these panels. All arms are scored against the unchanged official label.

![amos_0035 sealed A1/A4/A5 overlay](figures/amos_0035_overlays.png)


| Canonical z (0-based) | GT liver pixels | A1 IoU | A4 IoU | A5 IoU |
| --- | --- | --- | --- | --- |
| 74 | 13526 | 46.23 | 52.34 | 57.41 |
| 77 | 15674 | 62.79 | 52.76 | 57.26 |
| 79 | 16454 | 55.63 | 54.18 | 54.38 |


### amos_0225

[Image-only montage](figures/amos_0225_image_only.png) · [Prediction/label overlay](figures/amos_0225_overlays.png)

A1/A4 mostly follow the annotated boundary on these central slices; A5 shows more circumferential spill into the adjacent lower-attenuation rim. This is an arm-specific spill example, not evidence for a causal contrast-phase diagnosis.

![amos_0225 sealed A1/A4/A5 overlay](figures/amos_0225_overlays.png)


| Canonical z (0-based) | GT liver pixels | A1 IoU | A4 IoU | A5 IoU |
| --- | --- | --- | --- | --- |
| 177 | 30776 | 85.49 | 84.54 | 74.53 |
| 183 | 35851 | 90.81 | 90.77 | 81.88 |
| 188 | 35904 | 91.69 | 91.26 | 84.08 |


### amos_0155

[Image-only montage](figures/amos_0155_image_only.png) · [Prediction/label overlay](figures/amos_0155_overlays.png)

All arms miss a separate anteromedial annotated component on the displayed slices. A4 additionally extends into a kidney-like posterior region at z64. The central panels do not establish the cause of the whole-case score.

![amos_0155 sealed A1/A4/A5 overlay](figures/amos_0155_overlays.png)


| Canonical z (0-based) | GT liver pixels | A1 IoU | A4 IoU | A5 IoU |
| --- | --- | --- | --- | --- |
| 64 | 11196 | 86.67 | 76.69 | 89.03 |
| 68 | 15911 | 83.56 | 82.80 | 83.75 |
| 71 | 20295 | 73.81 | 72.82 | 74.66 |


### amos_0071

[Image-only montage](figures/amos_0071_image_only.png) · [Prediction/label overlay](figures/amos_0071_overlays.png)

All arms cover most of the annotated liver in the selected central slices. Remaining differences are local boundary misses, small medial extensions and patchy prediction-only regions. The whole-case score also includes all other slices.

![amos_0071 sealed A1/A4/A5 overlay](figures/amos_0071_overlays.png)


| Canonical z (0-based) | GT liver pixels | A1 IoU | A4 IoU | A5 IoU |
| --- | --- | --- | --- | --- |
| 70 | 12982 | 89.21 | 89.63 | 90.65 |
| 73 | 15546 | 90.86 | 91.87 | 89.38 |
| 76 | 20599 | 83.53 | 85.37 | 82.87 |


The prediction/GT TP and FP counts on every displayed panel match the sealed Stage B slice counts. These observations identify spill, omission and possible reference-coverage problems, not their proven cause. No corrected masks, rescoring, exclusion or new predictions were made.

## 4. Metadata-only possible-repeat check

Producer: descriptive.py → [possible_repeats.json](possible_repeats.json), [metadata40.json](metadata40.json). Official CSV MD5 matched the prior provenance record; its SHA-256 is `cdb3ba1abe26940e71288fcae1c8f5839ff6428d169c2d7261453e8cc413e143`. No pixel comparison or score-based matching was used. Birth dates were checked for equality but are not published.


| Pair | Age / sex | Manufacturer / model | Same dimensions? | Same spacing? | Evidence |
| --- | --- | --- | --- | --- | --- |
| amos_0278 / amos_0281 | 045Y / F | SIEMENS / SOMATOM Force | False | False | Weak demographic/scanner collision only |
| amos_0289 / amos_0352 | 033Y / M | SIEMENS / SOMATOM Force | False | False | Weak demographic/scanner collision only |
| amos_0018 / amos_0170 | 058Y / M | TOSHIBA / Aquilion ONE | False | False | Weak demographic/scanner collision only |
| amos_0018 / amos_0084 | 058Y / M | TOSHIBA / Aquilion ONE | False | False | Weak demographic/scanner collision only |
| amos_0170 / amos_0084 | 058Y / M | TOSHIBA / Aquilion ONE | False | False | Weak demographic/scanner collision only |


Five pairs share recorded age, sex and scanner; none has matching dimensions or spacing. No same recorded birth-date/sex match or exact scanner/dimensions/spacing acquisition collision was found under the declared rules. Age, sex, manufacturer, model, acquisition date and site have zero missing entries among these 40 cases. This does NOT establish repeated patients or establish independence; anonymization and scanner reuse remain unresolved. Identity/source-cohort linkage would be required. No cases are merged or excluded.

## 5. Relations to coverage and mean liver HU

Producer: [relations.py](relations.py) → [relations.json](relations.json), [case_covariates.csv](case_covariates.csv). All 40 cases in every row. Total slices is header-derived; liver-bearing slice count and mean liver HU are label-derived. The response (IoU) always uses labels. Pearson/Spearman are descriptive; no p-value selection or causal inference. Slice counts can reflect spacing/coverage and cannot identify acquisition phase.

### primary


| Arm | Covariate | Spearman rho | Pearson r | n |
| --- | --- | --- | --- | --- |
| A1 | total_slices | 0.3276 | 0.3531 | 40 |
| A1 | liver_bearing_slices | 0.3729 | 0.3453 | 40 |
| A1 | mean_liver_HU | -0.0169 | 0.0908 | 40 |
| A2 | total_slices | 0.5352 | 0.3927 | 40 |
| A2 | liver_bearing_slices | 0.5460 | 0.4252 | 40 |
| A2 | mean_liver_HU | 0.2251 | 0.0255 | 40 |
| A3 | total_slices | 0.5708 | 0.4065 | 40 |
| A3 | liver_bearing_slices | 0.5749 | 0.4382 | 40 |
| A3 | mean_liver_HU | 0.2184 | 0.0278 | 40 |
| A4 | total_slices | 0.5359 | 0.4635 | 40 |
| A4 | liver_bearing_slices | 0.5370 | 0.4518 | 40 |
| A4 | mean_liver_HU | 0.2326 | 0.2275 | 40 |
| A5 | total_slices | 0.5712 | 0.3523 | 40 |
| A5 | liver_bearing_slices | 0.6177 | 0.4151 | 40 |
| A5 | mean_liver_HU | 0.1019 | -0.0698 | 40 |


[Scatterplots](figures/primary_relations.png)

### secondary


| Arm | Covariate | Spearman rho | Pearson r | n |
| --- | --- | --- | --- | --- |
| A1 | total_slices | 0.3931 | 0.3746 | 40 |
| A1 | liver_bearing_slices | 0.3826 | 0.3517 | 40 |
| A1 | mean_liver_HU | 0.2137 | 0.2443 | 40 |
| A2 | total_slices | 0.5536 | 0.4275 | 40 |
| A2 | liver_bearing_slices | 0.5470 | 0.4446 | 40 |
| A2 | mean_liver_HU | 0.2737 | 0.1026 | 40 |
| A3 | total_slices | 0.5608 | 0.4374 | 40 |
| A3 | liver_bearing_slices | 0.5744 | 0.4570 | 40 |
| A3 | mean_liver_HU | 0.2448 | 0.0938 | 40 |
| A4 | total_slices | 0.5473 | 0.4824 | 40 |
| A4 | liver_bearing_slices | 0.5446 | 0.4612 | 40 |
| A4 | mean_liver_HU | 0.3053 | 0.2935 | 40 |
| A5 | total_slices | 0.5213 | 0.3601 | 40 |
| A5 | liver_bearing_slices | 0.5439 | 0.4028 | 40 |
| A5 | mean_liver_HU | 0.1914 | 0.0153 | 40 |


[Scatterplots](figures/secondary_relations.png)

Primary IoU has positive descriptive correlations with total/liver-bearing slice count across all arms; mean liver HU has weak/inconsistent correlations. This does not isolate a cause: spacing, acquisition coverage, reference completeness and anatomy may confound the associations. No correlation is used to select cases or adjust the pipeline.

### Case-level covariates (all 40)


| Case | Total slices | GT-bearing slices | GT span | Mean liver HU | Liver HU SD |
| --- | --- | --- | --- | --- | --- |
| amos_0278 | 232 | 73 | 73 | 112.45 | 29.94 |
| amos_0203 | 236 | 63 | 63 | 131.54 | 31.09 |
| amos_0307 | 251 | 78 | 78 | 111.73 | 21.61 |
| amos_0098 | 97 | 29 | 30 | 70.84 | 16.66 |
| amos_0289 | 219 | 81 | 81 | 92.05 | 22.63 |
| amos_0230 | 202 | 75 | 75 | 62.15 | 21.01 |
| amos_0321 | 192 | 65 | 65 | 67.60 | 19.47 |
| amos_0352 | 88 | 35 | 35 | 61.52 | 15.31 |
| amos_0018 | 104 | 31 | 31 | 83.07 | 17.07 |
| amos_0025 | 81 | 31 | 31 | 126.26 | 25.56 |
| amos_0035 | 93 | 29 | 29 | 57.97 | 15.87 |
| amos_0237 | 294 | 87 | 87 | 70.57 | 18.53 |
| amos_0233 | 307 | 78 | 78 | 64.24 | 16.63 |
| amos_0212 | 215 | 72 | 72 | 66.78 | 17.89 |
| amos_0170 | 124 | 31 | 31 | 68.99 | 19.48 |
| amos_0273 | 244 | 79 | 79 | 93.26 | 22.33 |
| amos_0190 | 133 | 36 | 36 | 66.76 | 18.09 |
| amos_0325 | 207 | 79 | 79 | 61.70 | 18.63 |
| amos_0344 | 279 | 62 | 62 | 70.12 | 18.39 |
| amos_0353 | 217 | 94 | 94 | 99.74 | 25.74 |
| amos_0071 | 135 | 30 | 30 | 68.34 | 20.05 |
| amos_0215 | 222 | 100 | 100 | 51.90 | 25.38 |
| amos_0023 | 86 | 34 | 39 | 69.90 | 18.13 |
| amos_0223 | 206 | 67 | 67 | 133.24 | 28.13 |
| amos_0159 | 133 | 39 | 39 | 98.40 | 16.79 |
| amos_0174 | 132 | 34 | 34 | 92.35 | 17.06 |
| amos_0155 | 131 | 39 | 39 | 104.26 | 18.19 |
| amos_0038 | 126 | 27 | 27 | 107.58 | 20.05 |
| amos_0064 | 89 | 37 | 37 | 80.56 | 23.77 |
| amos_0084 | 84 | 31 | 31 | 64.18 | 18.70 |
| amos_0152 | 79 | 36 | 36 | 120.93 | 19.06 |
| amos_0073 | 91 | 32 | 32 | 54.73 | 17.72 |
| amos_0086 | 80 | 35 | 35 | 69.67 | 17.54 |
| amos_0027 | 124 | 34 | 34 | 134.54 | 24.26 |
| amos_0225 | 214 | 57 | 57 | 170.62 | 44.91 |
| amos_0349 | 100 | 35 | 43 | 50.02 | 14.62 |
| amos_0281 | 205 | 69 | 69 | 54.56 | 15.89 |
| amos_0063 | 112 | 27 | 63 | 81.08 | 14.19 |
| amos_0323 | 221 | 72 | 72 | 116.11 | 24.03 |
| amos_0094 | 91 | 33 | 33 | 72.49 | 17.30 |


## 6. Label-use ledger and integrity

CT label volume opens: **40**, one per case; CT label decodes: **40**. CT image opens: **46** (six image-only panels plus forty HU/overlay reads). MRI label opens/decodes/hashes: **0 / 0 / 0**. No MRI image member was opened. [LABEL_USE_LEDGER.json](LABEL_USE_LEDGER.json) lists each label member, case, timestamp and purpose; [access.jsonl](access.jsonl) also records decoded-member hashes and every prediction-array read.

The labels were used only for descriptive HU/case diagnostics and overlays; all new contrasts/summaries use the already sealed scores. Image-only panel content contains no labels, but its fixed slice selection uses existing label-derived ranges. No training, naming, selection of settings or inference occurred.

Image-only review sealed: `2026-11-06T11:39:38.116360+00:00`. First Round14 CT label open: `2026-11-06T11:39:38.705492+00:00`. Stage B input manifest: `5c60dea8e6fc699621afdf29668eb4475cc7c4bb3d35efeae63106dbb6db45a1`. Stage A seal: `80ae9f6001af556f09c4187494b1ed28dc9d607aa86b224c6c147133890f4f48`.

Input/member/prediction digests: [INPUTS.json](INPUTS.json). Verification outcomes: [VERIFICATION.json](VERIFICATION.json). Reproducible producing invocations: [commands.txt](commands.txt). No earlier artifact was changed.

## 7. UNVERIFIED and limits

- Contrast phase, bolus timing, original scanner window and clinical diagnosis are not established by the saved metadata. Mean liver HU is not a phase label.
- The cause of apparent annotation/geometry discordance in the selected cases is UNVERIFIED. Compressed hashes, affine/shape checks and overlay counts match existing seals; this demonstrates consistent reuse, not anatomical correctness of the source annotation. An independent review of original images and annotations would be needed; none is performed here.
- Possible repeated-patient metadata does not determine identity or independence. Bootstrap intervals treat the 40 cases as independent patients; that assumption remains UNVERIFIED.
- Three central slices per failure case do not describe every slice or prove a causal failure mechanism.
- All comparisons are post-hoc without multiplicity correction; no confirmatory arm superiority or pipeline adoption is inferred. The n=37 sensitivity estimate is not the external result.
- MRI remains sealed, paused and unscored. Nothing in this analysis changes frozen settings; AMOS CT is not used for tuning.
