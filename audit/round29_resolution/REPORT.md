# Round 29 · Whole-frame resolution pilot
**DOES NOT ADVANCE** under the predeclared resolution rule. On 128 AMOS development cases, every third slice (6,768 slices), the training-selected finer arm changed the mean of liver and spleen IoU by +0.823 percentage points (paired 99% interval -0.169 to +1.918). Liver changed by -1.076 and spleen by +2.721. Finer whole-frame features did not meet the declared improvement criterion.

| Arm or training-selection procedure | Rendering | Liver IoU | Spleen IoU | Liver Dice | Spleen Dice | 16-class mIoU |
|---|---|---:|---:|---:|---:|---:|
| A0 | U1 | 56.77 | 17.90 | 71.54 | 28.74 | 13.22 |
| A0 | U2 | 60.93 | 21.29 | 74.72 | 32.81 | 14.15 |
| A1 | U1 | 53.99 | 19.35 | 69.17 | 31.28 | 14.62 |
| A1 | U2 | 58.40 | 23.58 | 72.60 | 36.41 | 15.80 |
| A2 | U1 | 61.87 | 11.27 | 75.93 | 18.58 | 11.95 |
| A2 | U2 | 66.77 | 13.62 | 79.49 | 21.43 | 12.93 |
| finer | U1 | 55.69 | 20.62 | 70.65 | 33.13 | 13.72 |
| finer | U2 | 60.29 | 25.44 | 74.14 | 38.98 | 14.90 |
| joint | U1 | 56.33 | 21.92 | 71.24 | 34.94 | 13.57 |
| joint | U2 | 60.77 | 26.79 | 74.62 | 40.80 | 14.71 |

## Each finer arm versus A0 on the same patients

| Arm | Rendering | Liver delta [99% CI] | Spleen delta [99% CI] | Two-organ delta [99% CI] |
|---|---|---:|---:|---:|
| A1 | U1 | -2.78 [-3.71, -1.95] | +1.45 [-0.73, +3.81] | -0.66 [-1.76, +0.52] |
| A1 | U2 | -2.53 [-3.54, -1.62] | +2.29 [-0.57, +5.30] | -0.12 [-1.58, +1.44] |
| A2 | U1 | +5.11 [+2.97, +7.15] | -6.62 [-10.58, -2.70] | -0.76 [-2.59, +1.00] |
| A2 | U2 | +5.84 [+3.54, +8.08] | -7.67 [-12.66, -2.77] | -0.91 [-3.34, +1.40] |
| finer | U1 | -1.08 [-2.25, -0.01] | +2.72 [+0.60, +5.09] | +0.82 [-0.17, +1.92] |
| finer | U2 | -0.64 [-1.95, +0.53] | +4.15 [+1.44, +7.17] | +1.76 [+0.44, +3.22] |

## Held-out fold results and training-fitted diagnostics · U1

| Arm | Fold | K | Liver IoU | Spleen IoU | Liver subset IoU | Spleen subset IoU | Spleen clusters >5%, mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | all | 32,48 | 56.77 | 17.90 | 61.87 | 18.36 | 3.95 |
| A0 | 0 | 48 | 59.19 | 25.99 | 60.45 | 25.99 | 3.31 |
| A0 | 1 | 32 | 55.65 | 23.37 | 61.92 | 23.37 | 3.69 |
| A0 | 2 | 48 | 51.80 | 18.43 | 59.73 | 18.43 | 4.12 |
| A0 | 3 | 32 | 64.44 | 3.54 | 64.44 | 5.92 | 4.28 |
| A0 | 4 | 48 | 52.86 | 17.62 | 62.80 | 17.62 | 4.35 |
| A1 | all | 48 | 53.99 | 19.35 | 63.81 | 19.35 | 4.12 |
| A1 | 0 | 48 | 57.36 | 20.61 | 65.20 | 20.61 | 3.50 |
| A1 | 1 | 48 | 50.80 | 17.26 | 63.65 | 17.26 | 4.42 |
| A1 | 2 | 48 | 50.44 | 17.36 | 61.62 | 17.36 | 4.44 |
| A1 | 3 | 48 | 57.54 | 22.63 | 64.78 | 22.63 | 3.96 |
| A1 | 4 | 48 | 53.80 | 18.93 | 63.74 | 18.93 | 4.27 |
| A2 | all | 32 | 61.87 | 11.27 | 63.10 | 13.42 | 3.96 |
| A2 | 0 | 32 | 66.09 | 1.37 | 66.09 | 6.80 | 4.27 |
| A2 | 1 | 32 | 58.91 | 22.21 | 60.28 | 22.21 | 3.73 |
| A2 | 2 | 32 | 62.64 | 1.90 | 62.64 | 7.22 | 4.16 |
| A2 | 3 | 32 | 57.83 | 23.99 | 62.69 | 23.99 | 4.32 |
| A2 | 4 | 32 | 63.78 | 7.04 | 63.78 | 7.04 | 3.35 |

## Interpretation and methods

A0 is the sealed 448 B12 control. A1 uses reflect padding of 8 on right and bottom; offsets (0,0), (0,8), (8,0), (8,8) populate [0::2,0::2], [0::2,1::2], [1::2,0::2], [1::2,1::2]. The imported Round 9 shifted function uses the 768 token channels in place of its 15 output channels and an identity output transform. No text embedding enters the pipeline. A2 resizes the body crop to 672 and uses the pretrained dynamic positional interpolation. A0 used its original CPU fp16 features; A1/A2 used MPS forwards and fp16 storage. Consequently the arm comparison also includes small possible backend numerical differences. All assignments use the imported deterministic CPU function. U2 uses the frozen guided filter on each cluster channel followed by argmax. Per-fold choices use only outer-training cases under U1; the same shared K applies to both organs. The finer procedure chooses between A1 and A2, and the joint procedure additionally allows A0. No held-out labels informed those choices.

Paired contrasts and 99% intervals: PAIRED.csv. Overall and per-fold results, L1 (independent best cluster subsets by organ, fitted on pooled training counts), mean number of clusters containing over 5% of spleen voxels, empty-slice FP pixels and counts: SUMMARY.csv. Worst five and every case below 40% IoU: FAILURES.csv. Per-case data and choices: CASES.csv and SELECTION_*.json. The mIoU averages present-class IoUs per patient.

## Resources and limitations

Initial projection 7–11 hours under a 12-hour cap; full fp16 equivalent GiB A0 7.59 (reused), A1 30.36, A2 17.08, A3 30.36. A1 and A2 used case shards with feature hashes and deterministic replay. A3 omitted because its full cache exceeded available scratch above the 15-GiB reserve. No head training. A0 bitwise parity: 20 held-out triples passed (PARITY.json). TEST/MRI opens zero.

UNVERIFIED: A3 accuracy, all-slice and locked-test generalization, and between-seed variability. MANIFEST.sha256 authenticates the final evidence manifest.
