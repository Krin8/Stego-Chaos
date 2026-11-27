# Round 27 AMOS CT development results

All five training folds selected P1 at K=32, inside the grid of 16, 32 and 48. Across 128 held-out development cases, liver IoU was 54.0126% and spleen IoU was 12.7806%. Liver Dice was 69.4894% and spleen Dice was 21.9652%. The primary readout used nearest-neighbour rendering of raw cluster IDs and a 16-class one-to-one Hungarian mapping fitted on each outer training set. Figures are patient means over all native slices. Labels informed evaluation mapping and configuration selection. The five P1 heads each completed 500 updates on outer-training images. B12 used the earlier fold-local trained heads. B11 and V12 used the same residual with different skip features.

The initial head-off control and the original parity stop remain in the parent report. The amended trained-centre check reproduced all five B12 K48 fits bitwise. ALL_IDS_SEAL.json records the prediction receipts for all 128 cases. The matched full tables cover both renderings and all three mappings. Rows marked evaluated use held-out labels to fit their own mapping and are optimistic. Mean present-class IoU is macro-averaged within each patient before averaging patients. Each organ has its own IoU and Dice.

| Feature at K32, primary protocol | Liver IoU | Spleen IoU |
|---|---:|---:|
| B12 | 20.66% | 7.05% |
| B11 | 22.79% | 7.53% |
| V12 | 24.12% | 7.85% |
| P1 | 54.01% | 12.78% |

## Historical comparisons

Differences below are selected Round 27 minus the historical pipeline, in percentage points. The whole-frame and ROI references used organ naming and refinement, with development-label calibration. The ROI pipeline also changes the field of view.

| Reference | Organ | Difference | Paired 99% interval |
|---|---|---:|---:|
| W_K48 | liver | -20.20 | [-21.21, -19.19] |
| W_K48 | spleen | -11.87 | [-17.04, -6.92] |
| ROI_selected | liver | 46.58 | [43.75, 49.16] |
| ROI_selected | spleen | -59.42 | [-62.64, -55.76] |

## Result files

SUMMARY.csv and FOLD.csv cover each configuration, mapping and render. PER_CASE_ALL.csv includes fragmentation and empty-slice false positives. FAILURES.csv lists the five lowest cases and every case below 40% for each organ. PAIRED_99CI.csv contains the matched feature and historical comparisons, using 10,000 patient resamples with seed 20261112. PRIMARY.csv lists all selected held-out predictions by case. SCORING_LEDGER.json summarizes the actual development member opens. TEST and MRI opens were zero. MANIFEST.sha256 authenticates MANIFEST.json.

## UNVERIFIED

Locked-test performance and variation across training seeds remain unmeasured. A future authorized final refit would fit the P1 head and K32 centres on all development images, lock the artifacts and development evaluation mapping, then generate test IDs before scoring. No all-development refit was performed.
