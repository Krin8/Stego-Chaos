# Round 18 sampled-development results

EXPLORATORY development; label-free inference with label-assisted development choices.

every third slice over whole DEV volume; native512 pooled per case. All scores are unconditional.

| Arm | Organ | IoU ± SD (%) | Dice ± SD (%) | Δ vs R16 [99% CI] (points) | Abstentions /128 |
|---|---|---:|---:|---:|---:|
| Round16-reference | liver | 77.79 ± 8.57 | 87.22 ± 6.05 | +0.00 [+0.00, +0.00] | 0 |
| Round16-reference | spleen | 2.67 ± 3.94 | 4.92 ± 7.16 | +0.00 [+0.00, +0.00] | 76 |
| D1 | liver | 78.74 ± 8.32 | 87.84 ± 5.90 | +0.95 [-0.42, +2.43] | 0 |
| D1 | spleen | 52.33 ± 16.77 | 66.99 ± 15.88 | +49.67 [+45.96, +53.18] | 0 |
| D1-shift | liver | 79.45 ± 8.77 | 88.25 ± 6.24 | +1.66 [+0.13, +3.27] | 0 |
| D1-shift | spleen | 55.70 ± 16.97 | 69.89 ± 15.43 | +53.03 [+49.28, +56.60] | 0 |
| D2 | liver | 6.60 ± 3.10 | 12.23 ± 5.35 | -71.19 [-73.21, -68.88] | 0 |
| D2 | spleen | 40.03 ± 16.46 | 55.16 ± 17.40 | +37.36 [+33.75, +40.88] | 0 |
| D2-shift | liver | 6.77 ± 3.14 | 12.53 ± 5.41 | -71.01 [-73.04, -68.70] | 0 |
| D2-shift | spleen | 40.89 ± 17.28 | 55.87 ± 18.06 | +38.23 [+34.39, +41.93] | 0 |
| global-K24 | liver | 77.56 ± 8.57 | 87.07 ± 6.08 | -0.23 [-0.62, +0.11] | 0 |
| global-K24 | spleen | 0.00 ± 0.00 | 0.00 ± 0.00 | -2.67 [-3.56, -1.79] | 128 |
| global-K32 | liver | 77.23 ± 8.89 | 86.83 ± 6.48 | -0.56 [-1.06, -0.06] | 0 |
| global-K32 | spleen | 0.00 ± 0.00 | 0.00 ± 0.00 | -2.67 [-3.56, -1.79] | 128 |
| global-K48 | liver | 30.21 ± 37.64 | 34.25 ± 42.42 | -47.58 [-55.75, -39.01] | 77 |
| global-K48 | spleen | 0.00 ± 0.00 | 0.00 ± 0.00 | -2.67 [-3.56, -1.79] | 128 |
| global-selected | liver | 77.60 ± 8.61 | 87.09 ± 6.12 | -0.19 [-0.60, +0.17] | 0 |
| global-selected | spleen | 0.00 ± 0.00 | 0.00 ± 0.00 | -2.67 [-3.56, -1.79] | 128 |
| roi-K16 | liver | 1.18 ± 2.72 | 2.20 ± 5.01 | -76.61 [-78.54, -74.37] | 103 |
| roi-K16 | spleen | 0.00 ± 0.00 | 0.00 ± 0.00 | -2.67 [-3.56, -1.79] | 128 |
| roi-K32 | liver | 0.00 ± 0.00 | 0.00 ± 0.00 | -77.79 [-79.63, -75.64] | 128 |
| roi-K32 | spleen | 0.00 ± 0.00 | 0.00 ± 0.00 | -2.67 [-3.56, -1.79] | 128 |
| roi-selected | liver | 1.18 ± 2.72 | 2.20 ± 5.01 | -76.61 [-78.54, -74.37] | 103 |
| roi-selected | spleen | 0.00 ± 0.00 | 0.00 ± 0.00 | -2.67 [-3.56, -1.79] | 128 |

Per-case values, all grids, selection records, conditional rows, fold results and empty-slice false positives are in RESULTS_SAMPLED.json and the hash-bound source count tables.

Part C: all-slice spleen teacher generation is required; sampled reporting is not completion of Round 18.

Round 17 supervised probes are diagnostic ceilings, not competing label-free methods. Their recorded values remain descriptive context only.

UNVERIFIED: external transfer; clinical suitability; true patient independence beyond the declared metadata grouping. TEST and MRI remain excluded.
