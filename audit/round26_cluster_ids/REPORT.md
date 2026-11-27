# Cluster-ID evaluation | all native slices, 128 AMOS development cases

One-to-one Hungarian matching maximizes voxel overlap after prediction. The mapping is global within each independently fitted fold and arm. Unmatched IDs receive no class credit; outside the crop is fixed background. Raw predictions are the cluster_ids arrays in RAW_OUTPUTS.csv. No prompt scores, threshold, refinement or trained head entered these predictions. K=48 and the ROI had prior development history.

| K | Frame | Background IoU (%) | Liver IoU (%) | Spleen IoU (%) |
|---|---|---:|---:|---:|
| 32 | W | 54.5491 | 61.7044 | 10.9357 |
| 32 | R | 81.6550 | 4.7724 | 41.0491 |
| 48 | W | 49.5420 | 53.0796 | 21.0518 |
| 48 | R | 81.2927 | 4.5900 | 52.0095 |
| 64 | W | 47.8682 | 41.3254 | 20.4494 |
| 64 | R | 81.1273 | 4.0726 | 51.6034 |
| 96 | W | 37.6793 | 34.5058 | 26.6889 |
| 96 | R | 80.8406 | 3.1022 | 51.9511 |

W = whole frame; R = spleen region. Scores average per-case IoU. Ground truth supplies the retrospective mapping on the scored cases. This is an alignment diagnostic; it does not name a new case independently. Actual label member opens: 128 DEV, zero TEST and MRI.
