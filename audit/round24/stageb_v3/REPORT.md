# Round 24 held-out results

All figures use all slices of 128 AMOS development cases, pooled within each case and averaged across cases in the five outer folds. The bootstrap uses 10,000 paired case resamples and seed 20261112.

| Method, all-slice OOF | Liver IoU | Liver Dice | Spleen IoU | Spleen Dice |
|---|---:|---:|---:|---:|
| Round 16 selected K-means | 77.80% | 87.23% | 2.68% | 4.95% |
| Round 20 dense B1 | 80.76% | 89.11% | 59.96% | 73.09% |
| W fold-selected thresholds | 74.63% | 85.01% | 27.29% | 36.68% |
| W fixed 0.30, secondary | 63.14% | 76.40% | 18.42% | 23.88% |
| R fold-selected thresholds | 7.43% | 13.59% | 72.20% | 82.49% |
| R fixed 0.30, secondary | 4.98% | 9.29% | 72.30% | 82.57% |

[Selected K, snapshot, thresholds and grid-edge flags by fold](FOLD_SELECTIONS.csv).

## W arm

Selected L3 spleen IoU 27.29%, liver IoU 74.63%. Spleen delta versus Round 16 +24.61 points (99% CI +18.72 to +30.53). The advancement rule was missed.

- Liver Dice 85.01%. IoU difference from B1 -6.12 points (99% CI -8.43 to -3.81).
- Spleen Dice 36.68%. IoU difference from B1 -32.67 points (99% CI -38.46 to -26.92).

Across trained snapshots and K, matched spleen L1 differences from head-off range from -12.73 to +2.24 points. The +10-point diagnostic was missed.

## R arm

Selected L3 spleen IoU 72.20%, liver IoU 7.43%. Spleen delta versus Round 16 +69.52 points (99% CI +65.31 to +73.17). The advancement rule was missed.

- Liver Dice 13.59%. IoU difference from B1 -73.33 points (99% CI -75.47 to -70.87).
- Spleen Dice 82.49%. IoU difference from B1 +12.24 points (99% CI +8.78 to +15.78).

Across trained snapshots and K, matched spleen L1 differences from head-off range from -31.48 to -2.06 points. The +10-point diagnostic was missed.

## Tables and evidence

[Full trajectories and paired intervals](TRAJECTORIES.csv) · [Fold-specific scores](FOLDS.csv) · [Case scores and empty-slice false positives](PER_CASE_ALL_SLICES.csv) · [Fold selections](selections/) · [All-slice seal and teacher list](HELDOUT_GLOBAL_SEAL.json). The fixed-0.30 rows are secondary.

## Label-use ledger

414 training-role DEV opens and 128 held-out DEV opens in v3. TEST and MRI opens were zero. Earlier v2 had 108 DEV training-role decode events. [Actual member opens](MEMBER_OPENS.jsonl).

## UNVERIFIED

Generalization to the locked TEST set, MRI, and another training seed remains unmeasured.

The global report manifest and its SHA-256 sidecar are stored alongside this report.
