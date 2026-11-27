# Round 17 S0d K=32: liver and background IoU

This is a post-hoc, label-assisted three-class extension of the Round 17 S0d K=32 ROI K-means result. It reuses the Round 17 spleen subset unchanged, chooses a disjoint liver cluster subset on each fold’s training labels, and assigns all other clusters/pixels to background. It is a development analysis, not an untouched test result.

Declaration SHA-256: `935f1cc0a1004645c90e1863cb6a3c3ed4fbb0bf339c2808af61a9a83faeeda5`  
Manifest SHA-256: `350e302caba9540327fd95ccf510efa95de45b087e77ad9800bfb16bafe81689`

## Results

Scores are native 512×512, pooled over every-third sampled slices within each case, then averaged across 128 DEVELOPMENT cases. “Micro” pools all scored pixels before computing the metric. Sample SD is across case-level IoU/Dice.

| Class | Case-mean IoU ± sample SD | Case-mean Dice ± sample SD | Micro IoU | Micro Dice |
|---|---:|---:|---:|---:|
| Liver | 4.89% ± 2.38% | 9.22% ± 4.24% | 4.99% | 9.50% |
| Spleen | 37.58% ± 12.44% | 53.42% ± 13.63% | 38.01% | 55.08% |
| Background | 97.79% ± 0.86% | 98.88% ± 0.44% | 97.68% | 98.83% |

The Round 17 spleen-only result is reproduced exactly on all 128 held-out cases: maximum absolute per-case IoU difference is 0.00. The new classwise result is **liver IoU 4.89%** by case mean (4.99% micro) and **background IoU 97.79%** by case mean (97.68% micro). The low liver score is expected from this arm’s spleen-focused patient-left/posterior ROI: most liver pixels lie outside that ROI and are therefore predicted as background. Background IoU is high partly because background dominates the image.

## Fold-level case means

| Fold | Cases | Liver IoU | Spleen IoU | Background IoU |
|---:|---:|---:|---:|---:|
| 0 | 26 | 4.96% ± 2.87% | 36.43% ± 13.26% | 97.81% ± 0.89% |
| 1 | 26 | 4.33% ± 1.60% | 35.34% ± 13.54% | 97.81% ± 0.69% |
| 2 | 25 | 5.03% ± 2.04% | 38.52% ± 10.42% | 97.78% ± 1.10% |
| 3 | 25 | 5.03% ± 2.68% | 37.90% ± 12.22% | 97.69% ± 0.92% |
| 4 | 26 | 5.11% ± 2.61% | 39.77% ± 12.92% | 97.86% ± 0.71% |

Fold-specific subsets (IDs are K-means cluster indices):

| Fold | Fixed spleen subset (Round 17) | Newly selected disjoint liver subset |
|---:|---|---|
| 0 | [15] | [16] |
| 1 | [6] | [22] |
| 2 | [31] | [30] |
| 3 | [22] | [3] |
| 4 | [20] | [31] |

## Evaluation details

- Five patient-group folds; the original fold-specific K=32 ROI centres and original spleen best-subset assignments were reused. No clusters were refit.
- Liver cluster subset was selected by the declared Round 17 best-subset prefix rule on each outer-training fold only.
- Predicted class assignment: fixed spleen subset → spleen; disjoint liver subset → liver; remaining clusters and pixels outside the ROI → background. Ground-truth background is all labels except liver and spleen.
- The Round 17 S0d result evaluated only spleen. This added liver/background scoring is a new label-assisted mapping; it is not the same as the original S0d output.
- Counts are per-case pooled over sampled slices, not an average of slice IoUs.

## Label-use ledger

- Stage A: 0 label reads. Cluster-ID maps were generated from hash-verified features and saved centres; seal SHA-256 `9aa0d5180b29d5313516f7b328f1fb283d6a4fbf417c2ebc120e0445a1919a30`.
- Stage B: 512 training-fold derived-mask reads and 128 held-out derived-mask reads across 5 folds; 128 unique DEV cases. Two format checks on the existing `amos_0006` derived target cache are also logged: one listed NPZ keys only; one loaded the packed array to read its shape, without inspecting mask values.
- Only pre-existing Round 18 derived target caches were used; no raw archive label member was opened. TEST labels/features and MRI inputs: 0 opens. Full event ledger: [`LABEL_ACCESS.jsonl`](stageB/LABEL_ACCESS.jsonl).

## Audit files

- Stage A maps: 640 fold/case map files, all hashed in `stageA/STAGE_A_SEAL.json`.
- Stage B selections and classwise per-case/fold results: `stageB/selections/` and `stageB/RESULTS.json`.
- Manifest: [`MANIFEST.json`](MANIFEST.json); SHA-256 `5fd3f063a27eb67becce903fa37102ef27ffc4e329e70474a437ea69e00e2d4d`.

## Limitations

- This only measures the Round 17 ROI K=32 clustering arm. The ROI was designed for spleen, so its liver score should not be interpreted as liver performance of the whole-frame K-means pipeline.
- Cluster naming is label-assisted for this diagnostic. It estimates a classwise mapping ceiling under the declared fold protocol, not a label-free deployable result.
- True patient identity and independence remain as documented in Round 15; this analysis does not re-audit them.
