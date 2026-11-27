# Round 18 report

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

Part C completed: 128 all-slice OOF spleen teacher volumes sealed and independently hash-verified. All-slice teacher masks are not scored in this round; the scores above apply to every-third slices.

Round 17 supervised probes are diagnostic ceilings, not competing label-free methods. Their recorded values remain descriptive context only.

UNVERIFIED: external transfer; clinical suitability; true patient independence beyond the declared metadata grouping. TEST and MRI remain excluded.

## Teacher seal and label ledger

Teacher manifest SHA-256: `44961a7a969e2c2ebc8205cc83d2dfdc062a5778b893e35b99d1e04ce842d003`. 20186 all-slice predictions; 256 output-file hashes and 128 unit receipts verified. Teachers: `/Users/navneetbavineni/stego_scratch/round18/spleen_teachers`. Each case is excluded from its own configuration-selection training list. Stage A and Part C label opens: 0. Stage B actions: `{'label_member_open': 128, 'label_decoded': 128, 'derived_label_read': 640, 'derived_counts_read': 512}`; DEV only, TEST 0, MRI 0. Detailed case/slice/purpose records: STAGE_B_LABEL_ACCESS.jsonl.

## Fold selections and edge flags

|Fold|Arm|Organ|K|Scale|Threshold|Edge flags|
|---|---|---|---|---|---|---|
|0|D1|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|0|D1|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|0|D1-shift|liver|—|0.5|0.2|{'scale': True, 'threshold': False}|
|0|D1-shift|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|0|D2|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|0|D2|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|0|D2-shift|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|0|D2-shift|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|0|global-K24|liver|24|—|0.2|{'K': True, 'liver': False, 'spleen': False}|
|0|global-K24|spleen|24|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|0|global-K32|liver|32|—|0.1|{'K': False, 'liver': True, 'spleen': False}|
|0|global-K32|spleen|32|—|0.3|{'K': False, 'liver': True, 'spleen': False}|
|0|global-K48|liver|48|—|0.15|{'K': True, 'liver': False, 'spleen': False}|
|0|global-K48|spleen|48|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|0|global-selected|liver|24|—|0.2|{'K': True, 'liver': False, 'spleen': False}|
|0|global-selected|spleen|24|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|0|roi-K16|liver|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|0|roi-K16|spleen|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|0|roi-K32|liver|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|0|roi-K32|spleen|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|0|roi-selected|liver|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|0|roi-selected|spleen|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|D1|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|1|D1|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|1|D1-shift|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|1|D1-shift|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|1|D2|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|1|D2|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|1|D2-shift|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|1|D2-shift|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|1|global-K24|liver|24|—|0.15|{'K': True, 'liver': False, 'spleen': False}|
|1|global-K24|spleen|24|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|global-K32|liver|32|—|0.15|{'K': False, 'liver': False, 'spleen': False}|
|1|global-K32|spleen|32|—|0.3|{'K': False, 'liver': False, 'spleen': False}|
|1|global-K48|liver|48|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|global-K48|spleen|48|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|global-selected|liver|32|—|0.15|{'K': False, 'liver': False, 'spleen': False}|
|1|global-selected|spleen|32|—|0.3|{'K': False, 'liver': False, 'spleen': False}|
|1|roi-K16|liver|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|roi-K16|spleen|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|roi-K32|liver|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|roi-K32|spleen|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|roi-selected|liver|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|1|roi-selected|spleen|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|D1|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|2|D1|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|2|D1-shift|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|2|D1-shift|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|2|D2|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|2|D2|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|2|D2-shift|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|2|D2-shift|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|2|global-K24|liver|24|—|0.2|{'K': True, 'liver': False, 'spleen': False}|
|2|global-K24|spleen|24|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|global-K32|liver|32|—|0.1|{'K': False, 'liver': True, 'spleen': False}|
|2|global-K32|spleen|32|—|0.3|{'K': False, 'liver': True, 'spleen': False}|
|2|global-K48|liver|48|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|global-K48|spleen|48|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|global-selected|liver|24|—|0.2|{'K': True, 'liver': False, 'spleen': False}|
|2|global-selected|spleen|24|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|roi-K16|liver|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|roi-K16|spleen|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|roi-K32|liver|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|roi-K32|spleen|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|roi-selected|liver|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|2|roi-selected|spleen|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|3|D1|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|3|D1|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|3|D1-shift|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|3|D1-shift|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|3|D2|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|3|D2|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|3|D2-shift|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|3|D2-shift|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|3|global-K24|liver|24|—|0.2|{'K': True, 'liver': False, 'spleen': False}|
|3|global-K24|spleen|24|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|3|global-K32|liver|32|—|0.15|{'K': False, 'liver': False, 'spleen': False}|
|3|global-K32|spleen|32|—|0.3|{'K': False, 'liver': False, 'spleen': False}|
|3|global-K48|liver|48|—|0.1|{'K': True, 'liver': True, 'spleen': False}|
|3|global-K48|spleen|48|—|0.3|{'K': True, 'liver': True, 'spleen': False}|
|3|global-selected|liver|32|—|0.15|{'K': False, 'liver': False, 'spleen': False}|
|3|global-selected|spleen|32|—|0.3|{'K': False, 'liver': False, 'spleen': False}|
|3|roi-K16|liver|16|—|0.1|{'K': True, 'liver': True, 'spleen': False}|
|3|roi-K16|spleen|16|—|0.3|{'K': True, 'liver': True, 'spleen': False}|
|3|roi-K32|liver|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|3|roi-K32|spleen|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|3|roi-selected|liver|16|—|0.1|{'K': True, 'liver': True, 'spleen': False}|
|3|roi-selected|spleen|16|—|0.3|{'K': True, 'liver': True, 'spleen': False}|
|4|D1|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|4|D1|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|4|D1-shift|liver|—|0.5|0.25|{'scale': True, 'threshold': False}|
|4|D1-shift|spleen|—|0.5|0.4|{'scale': True, 'threshold': False}|
|4|D2|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|4|D2|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|4|D2-shift|liver|—|2.0|0.1|{'scale': True, 'threshold': True}|
|4|D2-shift|spleen|—|0.5|0.5|{'scale': True, 'threshold': True}|
|4|global-K24|liver|24|—|0.2|{'K': True, 'liver': False, 'spleen': False}|
|4|global-K24|spleen|24|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|4|global-K32|liver|32|—|0.15|{'K': False, 'liver': False, 'spleen': False}|
|4|global-K32|spleen|32|—|0.3|{'K': False, 'liver': False, 'spleen': False}|
|4|global-K48|liver|48|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|4|global-K48|spleen|48|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|4|global-selected|liver|32|—|0.15|{'K': False, 'liver': False, 'spleen': False}|
|4|global-selected|spleen|32|—|0.3|{'K': False, 'liver': False, 'spleen': False}|
|4|roi-K16|liver|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|4|roi-K16|spleen|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|4|roi-K32|liver|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|4|roi-K32|spleen|32|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|4|roi-selected|liver|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|
|4|roi-selected|spleen|16|—|0.3|{'K': True, 'liver': False, 'spleen': False}|

## Per-fold results

|Fold|Arm|Organ|n|IoU %|Dice %|Abstentions|
|---|---|---|---|---|---|---|
|0|Round16-reference|liver|26|78.65|87.83|0|
|1|Round16-reference|liver|26|78.15|87.62|0|
|2|Round16-reference|liver|25|74.94|85.00|0|
|3|Round16-reference|liver|25|79.12|88.21|0|
|4|Round16-reference|liver|26|78.03|87.39|0|
|0|Round16-reference|spleen|26|0.00|0.00|26|
|1|Round16-reference|spleen|26|6.66|12.29|0|
|2|Round16-reference|spleen|25|0.00|0.00|25|
|3|Round16-reference|spleen|25|0.00|0.00|25|
|4|Round16-reference|spleen|26|6.47|11.94|0|
|0|D1|liver|26|78.25|87.43|0|
|1|D1|liver|26|79.28|88.33|0|
|2|D1|liver|25|77.75|87.12|0|
|3|D1|liver|25|79.13|88.12|0|
|4|D1|liver|26|79.27|88.15|0|
|0|D1|spleen|26|52.83|67.87|0|
|1|D1|spleen|26|56.34|70.82|0|
|2|D1|spleen|25|49.20|64.76|0|
|3|D1|spleen|25|53.80|68.28|0|
|4|D1|spleen|26|49.43|63.19|0|
|0|D1-shift|liver|26|78.34|87.38|0|
|1|D1-shift|liver|26|80.14|88.86|0|
|2|D1-shift|liver|25|78.66|87.67|0|
|3|D1-shift|liver|25|80.03|88.68|0|
|4|D1-shift|liver|26|80.08|88.65|0|
|0|D1-shift|spleen|26|55.55|70.08|0|
|1|D1-shift|spleen|26|59.63|73.63|0|
|2|D1-shift|spleen|25|53.05|68.11|0|
|3|D1-shift|spleen|25|57.43|71.05|0|
|4|D1-shift|spleen|26|52.79|66.57|0|
|0|D2|liver|26|6.78|12.44|0|
|1|D2|liver|26|6.29|11.76|0|
|2|D2|liver|25|6.66|12.37|0|
|3|D2|liver|25|6.44|11.96|0|
|4|D2|liver|26|6.85|12.64|0|
|0|D2|spleen|26|40.26|56.03|0|
|1|D2|spleen|26|40.79|55.98|0|
|2|D2|spleen|25|37.90|53.35|0|
|3|D2|spleen|25|41.22|56.17|0|
|4|D2|spleen|26|39.93|54.26|0|
|0|D2-shift|liver|26|6.97|12.78|0|
|1|D2-shift|liver|26|6.44|12.01|0|
|2|D2-shift|liver|25|6.89|12.76|0|
|3|D2-shift|liver|25|6.53|12.13|0|
|4|D2-shift|liver|26|7.04|12.98|0|
|0|D2-shift|spleen|26|41.07|56.61|0|
|1|D2-shift|spleen|26|41.09|56.08|0|
|2|D2-shift|spleen|25|38.96|54.35|0|
|3|D2-shift|spleen|25|42.30|57.20|0|
|4|D2-shift|spleen|26|41.02|55.12|0|
|0|global-K24|liver|26|78.58|87.79|0|
|1|global-K24|liver|26|78.08|87.58|0|
|2|global-K24|liver|25|73.97|84.36|0|
|3|global-K24|liver|25|79.08|88.18|0|
|4|global-K24|liver|26|78.00|87.38|0|
|0|global-K24|spleen|26|0.00|0.00|26|
|1|global-K24|spleen|26|0.00|0.00|26|
|2|global-K24|spleen|25|0.00|0.00|25|
|3|global-K24|spleen|25|0.00|0.00|25|
|4|global-K24|spleen|26|0.00|0.00|26|
|0|global-K32|liver|26|77.77|87.29|0|
|1|global-K32|liver|26|78.10|87.59|0|
|2|global-K32|liver|25|72.94|83.54|0|
|3|global-K32|liver|25|79.10|88.19|0|
|4|global-K32|liver|26|78.17|87.48|0|
|0|global-K32|spleen|26|0.00|0.00|26|
|1|global-K32|spleen|26|0.00|0.00|26|
|2|global-K32|spleen|25|0.00|0.00|25|
|3|global-K32|spleen|25|0.00|0.00|25|
|4|global-K32|spleen|26|0.00|0.00|26|
|0|global-K48|liver|26|78.61|87.83|0|
|1|global-K48|liver|26|0.00|0.00|26|
|2|global-K48|liver|25|0.00|0.00|25|
|3|global-K48|liver|25|72.91|84.01|0|
|4|global-K48|liver|26|0.00|0.00|26|
|0|global-K48|spleen|26|0.00|0.00|26|
|1|global-K48|spleen|26|0.00|0.00|26|
|2|global-K48|spleen|25|0.00|0.00|25|
|3|global-K48|spleen|25|0.00|0.00|25|
|4|global-K48|spleen|26|0.00|0.00|26|
|0|global-selected|liver|26|78.58|87.79|0|
|1|global-selected|liver|26|78.10|87.59|0|
|2|global-selected|liver|25|73.97|84.36|0|
|3|global-selected|liver|25|79.10|88.19|0|
|4|global-selected|liver|26|78.17|87.48|0|
|0|global-selected|spleen|26|0.00|0.00|26|
|1|global-selected|spleen|26|0.00|0.00|26|
|2|global-selected|spleen|25|0.00|0.00|25|
|3|global-selected|spleen|25|0.00|0.00|25|
|4|global-selected|spleen|26|0.00|0.00|26|
|0|roi-K16|liver|26|0.00|0.00|26|
|1|roi-K16|liver|26|0.00|0.00|26|
|2|roi-K16|liver|25|0.00|0.00|25|
|3|roi-K16|liver|25|6.05|11.27|0|
|4|roi-K16|liver|26|0.00|0.00|26|
|0|roi-K16|spleen|26|0.00|0.00|26|
|1|roi-K16|spleen|26|0.00|0.00|26|
|2|roi-K16|spleen|25|0.00|0.00|25|
|3|roi-K16|spleen|25|0.00|0.00|25|
|4|roi-K16|spleen|26|0.00|0.00|26|
|0|roi-K32|liver|26|0.00|0.00|26|
|1|roi-K32|liver|26|0.00|0.00|26|
|2|roi-K32|liver|25|0.00|0.00|25|
|3|roi-K32|liver|25|0.00|0.00|25|
|4|roi-K32|liver|26|0.00|0.00|26|
|0|roi-K32|spleen|26|0.00|0.00|26|
|1|roi-K32|spleen|26|0.00|0.00|26|
|2|roi-K32|spleen|25|0.00|0.00|25|
|3|roi-K32|spleen|25|0.00|0.00|25|
|4|roi-K32|spleen|26|0.00|0.00|26|
|0|roi-selected|liver|26|0.00|0.00|26|
|1|roi-selected|liver|26|0.00|0.00|26|
|2|roi-selected|liver|25|0.00|0.00|25|
|3|roi-selected|liver|25|6.05|11.27|0|
|4|roi-selected|liver|26|0.00|0.00|26|
|0|roi-selected|spleen|26|0.00|0.00|26|
|1|roi-selected|spleen|26|0.00|0.00|26|
|2|roi-selected|spleen|25|0.00|0.00|25|
|3|roi-selected|spleen|25|0.00|0.00|25|
|4|roi-selected|spleen|26|0.00|0.00|26|

## Empty-label slices and conditional scores

|Arm|Organ|Empty-GT slices|FP pixels on empty GT|Empty-GT slices with FP|Conditional n|Conditional IoU %|
|---|---|---|---|---|---|---|
|Round16-reference|liver|4643|155889|67|128|77.78950300055014|
|Round16-reference|spleen|5497|4943574|485|52|6.5628131565401855|
|D1|liver|4643|537035|266|128|78.74169979090036|
|D1|spleen|5497|786853|879|128|52.33390473815107|
|D1-shift|liver|4643|686012|323|128|79.45313693113903|
|D1-shift|spleen|5497|777726|769|128|55.69726538478017|
|D2|liver|4643|1365984|1394|128|6.602876441453436|
|D2|spleen|5497|4064296|2844|128|40.02882973587213|
|D2-shift|liver|4643|1458133|1366|128|6.774532439407525|
|D2-shift|spleen|5497|4038576|2785|128|40.89327311204544|
|global-K24|liver|4643|130413|45|128|77.55744783543983|
|global-K24|spleen|5497|0|0|0|undefined|
|global-K32|liver|4643|114736|44|128|77.2332922156812|
|global-K32|spleen|5497|0|0|0|undefined|
|global-K48|liver|4643|32020|12|51|75.81420417679496|
|global-K48|spleen|5497|0|0|0|undefined|
|global-selected|liver|4643|143855|50|128|77.59955916652741|
|global-selected|spleen|5497|0|0|0|undefined|
|roi-K16|liver|4643|1173591|336|25|6.050268707424322|
|roi-K16|spleen|5497|0|0|0|undefined|
|roi-K32|liver|4643|0|0|0|undefined|
|roi-K32|spleen|5497|0|0|0|undefined|
|roi-selected|liver|4643|1173591|336|25|6.050268707424322|
|roi-selected|spleen|5497|0|0|0|undefined|

## Interpretation and limits

Whole-frame dense V12 with shifts achieved sampled OOF spleen IoU 55.70%, versus 2.67% for the matched Round 16 reference. All extended K-means spleen arms abstained on every case. ROI dense readouts recovered some spleen but lost most liver coverage. Round 17 supervised probe ceilings (67.79% whole / 72.50% ROI) are descriptive diagnostics only. Every result is exploratory; inference is label-free with label-assisted development choices. All selected grid edges are reported above; none was extended. Round 16 liver teachers remain unchanged; no training was started.

Stage A integrity manifest: STAGE_A_MANIFEST.json. Final teacher verification: FINAL_VERIFICATION.json. Full per-case values and source hashes: RESULTS_SAMPLED.json. Final report integrity is bound by RESULT_MANIFEST.json and its SHA-256 sidecar.
