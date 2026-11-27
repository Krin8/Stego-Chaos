# Optimized P1 versus V3.1-shift (scale x1, threshold 0.4)

Comparison of saved scores only; no new predictions, fitting or label-file reads. Both use the same 20 CT patients, slice counts and native ground-truth foreground counts. All numbers are development results.

| Scope | P1 IoU mean ± SD % | V3.1 IoU mean ± SD % | V3.1 minus P1 pp [paired 99% CI] | P1 Dice % | V3.1 Dice % |
|---|---|---|---|---|---|
| all20 | 83.9818 ± 2.7652 | 84.8425 ± 2.1770 | +0.8607 [+0.0832, +1.6311] | 91.2702 | 91.7856 |
| train16 | 84.0426 ± 2.8716 | 84.9605 ± 2.3456 | +0.9178 [+0.0205, +1.8057] | 91.3047 | 91.8526 |
| val4 | 83.7386 ± 2.6645 | 84.3706 ± 1.4614 | +0.6320 [-0.4586, +2.0190] | 91.1324 | 91.5177 |

## Per-patient native comparison

| Patient | Split | Slices | P1 IoU % | V3.1 IoU % | V3.1 minus P1 pp |
|---|---|---|---|---|---|
| 1 | train | 93 | 87.5574 | 86.8717 | -0.6857 |
| 2 | train | 81 | 87.7465 | 89.7149 | +1.9684 |
| 5 | val | 95 | 86.4206 | 85.9503 | -0.4703 |
| 6 | val | 82 | 83.7008 | 84.7955 | +1.0948 |
| 8 | val | 98 | 80.1135 | 82.4405 | +2.3270 |
| 10 | train | 107 | 83.5914 | 84.9727 | +1.3813 |
| 14 | train | 93 | 80.5298 | 81.9707 | +1.4409 |
| 16 | train | 89 | 86.3086 | 84.1362 | -2.1724 |
| 18 | train | 106 | 81.6995 | 83.3613 | +1.6618 |
| 19 | train | 90 | 80.8232 | 81.8691 | +1.0459 |
| 21 | train | 170 | 88.6112 | 89.4863 | +0.8751 |
| 22 | train | 101 | 86.4913 | 87.1762 | +0.6849 |
| 23 | train | 180 | 85.5147 | 84.5962 | -0.9185 |
| 24 | train | 96 | 81.1127 | 83.1901 | +2.0774 |
| 25 | train | 118 | 79.0162 | 83.0077 | +3.9915 |
| 26 | train | 107 | 83.6128 | 85.6951 | +2.0823 |
| 27 | train | 182 | 84.7420 | 85.1094 | +0.3675 |
| 28 | train | 102 | 83.3190 | 84.2416 | +0.9225 |
| 29 | train | 154 | 84.0060 | 83.9683 | -0.0378 |
| 30 | val | 197 | 84.7194 | 84.2960 | -0.4234 |

## Interpretation limits

- P1 uses a head trained on train16, plus train16 K-means and N2. V3.1 uses frozen V12 dense text maps with prompt ensembling and half-patch shifts, without head training or K-means.
- Feature tap, naming mechanism, effective grid and refinement settings differ. This is not an isolated STEGO ablation.
- V3.1 settings and earlier choices used these development patients; P1 all20 includes its training/fitting patients. Neither is an untouched test.
- The paired 99% intervals resample patient differences 10,000 times using seed 20261015. They do not correct for historical selection, repeated experimentation or multiple comparisons.
- Pooled IoU/Dice are comparable here. Mean-slice values are deliberately not contrasted: the old Round9 scorer uses empty/empty=1 per slice while src2 uses zero.
- Producer: compare_v31.py. Input hashes, all patient rows, scope summaries and Dice intervals are in comparison_v31.json.
