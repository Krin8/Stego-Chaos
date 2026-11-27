# Round 28 matched comparison

**Primary absolute 10-point claim: FAIL.** The fold-selected frozen B12 baseline averaged 37.3063% across liver and spleen versus 33.3966% for P1. The paired difference was -3.9097 points (99% interval -5.1410 to -2.6905). Neither-organ-falls safeguard: False. Secondary relative gain: -10.480%; paired relative 99% interval -13.463% to -7.414%; secondary rule including safeguards: False.

## All-slice development results

| Rendering | Mapping | Organ | Frozen B12 IoU | P1 IoU | Difference in points |
|---|---|---|---:|---:|---:|
| U1 | M-A | liver | 56.742 | 54.013 | -2.730 |
| U1 | M-A | spleen | 17.870 | 12.781 | -5.090 |
| U1 | M-B | liver | 56.742 | 54.013 | -2.730 |
| U1 | M-B | spleen | 18.315 | 12.781 | -5.534 |
| U1 | M-D | liver | 56.659 | 56.270 | -0.388 |
| U1 | M-D | spleen | 18.315 | 12.781 | -5.534 |
| U2 | M-A | liver | 60.916 | 59.223 | -1.693 |
| U2 | M-A | spleen | 21.184 | 15.118 | -6.066 |
| U2 | M-B | liver | 60.916 | 59.223 | -1.693 |
| U2 | M-B | spleen | 21.682 | 15.118 | -6.563 |
| U2 | M-D | liver | 60.801 | 61.110 | +0.309 |
| U2 | M-D | spleen | 21.682 | 15.387 | -6.295 |

## Mapping diagnostic

M-D minus M-A on the same held-out cases, in absolute IoU points.

| Rendering | Organ | Frozen B12 change | P1 change |
|---|---|---:|---:|
| U1 | liver | -0.0835 | +2.2576 |
| U1 | spleen | +0.4446 | +0.0000 |
| U2 | liver | -0.1148 | +1.8878 |
| U2 | spleen | +0.4974 | +0.2687 |

## Selection and sensitivity

Selected K by outer fold (0 through 4): 48, 32, 48, 32, 48. Only training cases entered selection. B11 and V12 have no sealed head-off maps here. All tables use native all-slice held-out scoring. Sensitivity fixes the primary K and changes only which training slices supply the mapping.

| Rendering | Mapping | Change in liver IoU | Change in spleen IoU |
|---|---|---:|---:|
| U1 | M-A | +0.0000 | +0.0000 |
| U1 | M-B | +0.0000 | +0.0000 |
| U1 | M-D | +0.0000 | +0.0000 |
| U2 | M-A | +0.0000 | +0.0000 |
| U2 | M-B | +0.0000 | +0.0000 |
| U2 | M-D | +0.0000 | +0.0000 |

HEAD_OFF_SUMMARY.csv includes per-fold and overall Dice, IoU and mean present-class IoU (16 classes for M-A; three for M-B and M-D). PAIRED.csv includes 99% paired percentile intervals over 10,000 resamples, seed 20261112. BASELINE_CASES.csv records each paired case. Greedy M-D is a training-label-assisted diagnostic. It may miss the global optimum.

## Fidelity, runtime and checkpoints

The seeded 20-map sample reproduced the sealed maps bitwise. MAP_SEAL.json binds all case outputs; each includes the three K values and five fold assignments. ENVIRONMENT.json records the CPU float32 helper and GPU feature environment. The initial projection was 2–4 hours. The space and elapsed-time checks are in resources.jsonl. No new training. Prior P1 retained only the fixed final checkpoint at update 500 in each fold. Five fresh 1,000-update runs saving 100, 200, 300, 500 and 1,000 are estimated at 1.66 hours for training alone; full evaluation requires 75 snapshot/fold/K fits before reuse, plus rendering and scoring.

## UNVERIFIED

End-to-end cost for a future snapshot-selection arm, locked-test performance and between-seed variation are unmeasured. The parent report records the earlier missing-input status. This report supersedes that status.

## Run receipts

Map seal SHA-256: b2bf1fdb20df1a769be1c26d2b284e56ed57521b1f44428bf6ffa626c51129c5. Zero differences across 2,988,608 checked patch IDs. Total elapsed time through analysis: 1.46 hours. Lowest logged free capacity: 28.77 GiB. Actual development label-member opens: 640, including 512 training-role and 128 held-out scoring opens. TEST and MRI label opens: zero. MANIFEST.sha256 identifies the final report manifest.
