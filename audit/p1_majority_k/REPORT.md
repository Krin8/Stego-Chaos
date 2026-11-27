# P1 majority voting for liver and spleen

AMOS CT development, 128 cases and 6,768 sampled slices (every third axial slice). Means weight cases equally after pooling native pixel counts within each case. Direct shifted prompt + F1 masks supplied the binary votes. Each visible patch and then each P1 cluster required a strict foreground majority, independently for each organ and slice. Final masks retained the largest 26-connected component across the sampled stack.

The P1 seed-0 checkpoint and K=8 centres came from CHAOS. Additional codebooks used minibatch K-means on 119,616 sampled patches from the original 1,869 CHAOS training slices. All segmentation settings and head weights were fixed. No AMOS cases supplied training patches for these centres. Earlier threshold selection for the prompt baseline used development labels. All candidate predictions were sealed before opening any development target for the sweep. Both direct controls reproduced the original per-case IoU. K=8 spleen masks also reproduced the first vote run bitwise in all cases.

| Fixed K, all followed by 3D cleanup | Liver IoU (%) | Spleen IoU (%) | Both targets exceeded |
|---|---:|---:|---|
| Direct control | 80.1700 | 59.0361 | reference |
| 8 | 61.4557 | 3.6753 | no |
| 24 | 67.0264 | 10.2756 | no |
| 32 | 67.3134 | 15.0208 | no |
| 64 | 67.5501 | 17.9288 | no |
| 128 | 68.7389 | 25.1073 | no |
| 256 | 69.7913 | 32.7824 | no |
| 512 | 71.0380 | 38.3820 | no |
| 1024 | 71.9120 | 41.9894 | no |

## Out-of-fold selection

Each fold selected K on its other four folds. Shared K maximized the smaller of the two gains over the direct controls. The separate-K comparison selected K independently per organ. Ties favored smaller K. Results use held-out cases only.

**shared**. Liver 71.9120% and spleen 41.9894%.
- Liver paired difference -8.2580 points (99% bootstrap interval -8.7385 to -7.7061). 1/128 cases improved.
- Spleen paired difference -17.0467 points (99% bootstrap interval -18.9095 to -15.1082). 4/128 cases improved.

**organ specific**. Liver 71.9120% and spleen 41.9894%.
- Liver paired difference -8.2580 points (99% bootstrap interval -8.7385 to -7.7061). 1/128 cases improved.
- Spleen paired difference -17.0467 points (99% bootstrap interval -18.9095 to -15.1082). 4/128 cases improved.

| Held-out fold | Shared K | Liver-specific K | Spleen-specific K |
|---|---:|---:|---:|
| 0 | 1024 | 1024 | 1024 |
| 1 | 1024 | 1024 | 1024 |
| 2 | 1024 | 1024 | 1024 |
| 3 | 1024 | 1024 | 1024 |
| 4 | 1024 | 1024 | 1024 |

## Original K=8 vote

Before 3D cleanup, the spleen vote scored 3.5509% and direct prompts scored 55.6973%. After cleanup these were 3.6753% and 59.0361%. The vote retained foreground on 113 of 1937 slices with any direct spleen prediction. This measures loss of predicted foreground independently of ground truth.

Exploratory development comparison. Results apply to the specified majority rule, sampled scope and tested K values. Locked TEST and MRI were excluded. Each of 128 derived development targets was accessed for integrity verification and scoring; the case ledger lists each target path.
