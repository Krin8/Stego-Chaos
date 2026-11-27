# CT P1 correspondence training alignment

Training sums the linear and nonlinear projections, while the optimized P1 K8 input is the unnormalized nonlinear projection alone. In the shipped checkpoint the cosine between those two embeddings is 0.574 on a fixed train batch. With dropout disabled both branches received gradients under the control loss. See before.json. The frozen teacher is also channel-dropped during training; the upstream-derived dropout and cosine objective were preserved for both arms. This test isolates which branch receives the loss, not cosine versus Euclidean geometry.

One change: replace the code inside all three correspondence terms from linear + nonlinear to nonlinear only. Same teacher, random draws, dropout, weights, shifts and optimizer. The aligned head receives no gradient on the unused linear branch. Two freshly initialized seed-0 arms trained 500 batches each on fit12. Frozen B12 underwent no head training. All three received fit12-only K8, N2, size-25 guided filtering, identical threshold selection and native CT evaluation. Original four validation patients excluded.

| Scope | Arm | Selected threshold | N2 | Liver IoU ± SD | Liver Dice ± SD | IoU at .30 |
|---|---|---:|---:|---:|---:|---:|
| fit12 | frozen | 0.3 | 6 | 85.939 ± 1.868 | 92.428 ± 1.079 | 85.939 |
| fit12 | control | 0.2 | 2 | 85.330 ± 2.244 | 92.070 ± 1.310 | 82.861 |
| fit12 | aligned | 0.2 | 1 | 84.934 ± 2.353 | 91.837 ± 1.385 | 82.734 |
| heldout4 | frozen | 0.3 | 6 | 86.085 ± 2.043 | 92.512 ± 1.168 | 86.085 |
| heldout4 | control | 0.2 | 2 | 85.975 ± 1.730 | 92.452 ± 0.998 | 84.166 |
| heldout4 | aligned | 0.2 | 1 | 85.624 ± 1.667 | 92.249 ± 0.965 | 84.019 |

Held-out difference, aligned minus control -0.352 points; aligned minus frozen -0.461 points.

Each patient contributes equally, with native pixel counts pooled across slices. Per-patient results are in patients.csv. This is one development split and one seed. All 16 historical training patients informed earlier work. Earlier Round 12 native transductive all-20 scores have different fits, naming and refinement and cannot be compared directly with these numbers. The tested threshold grid ends at 0.15. No threshold extrapolation or val-set selection. No change to shipped weights.
