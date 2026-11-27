# CT P1 head versus frozen BiomedCLIP with matched K-means evaluation

All 20 patients, 2,341 native slices. Patient-pooled percentages, equal patient weights, sample SD. Paired percentile bootstrap uses 10,000 draws and seed 20261015.

| Representation | OOF liver IoU ± SD | OOF liver Dice ± SD | Thresholds, folds 1–5 |
|---|---:|---:|---|
| Trained optimized P1 seed 0 | 84.980 ± 1.832 | 91.870 ± 1.073 | 0.15, 0.15, 0.15, 0.15, 0.15 |
| Frozen B12 | 85.602 ± 1.922 | 92.231 ± 1.114 | 0.3, 0.3, 0.3, 0.3, 0.3 |

P1 minus frozen B12: -0.622 IoU points, paired 99% CI [-1.129090145514169, -0.0857488637199141]. At fixed 0.30: P1 82.045% vs frozen 85.602% (difference -3.557).

Naming: P1 N1 3, N2 3, N3 3. Frozen N3 6. Abstentions score empty. All threshold cells:

| Threshold | P1 IoU | Frozen IoU |
|---:|---:|---:|
| 0.50 | 72.085 | 78.812 |
| 0.40 | 77.575 | 83.505 |
| 0.30 | 82.045 | 85.602 |
| 0.25 | 83.722 | 85.238 |
| 0.20 | 84.767 | 83.601 |
| 0.15 | 84.980 | 80.186 |

Same patients, B12 patch features, all-20 transductive K8 fit scope, N3 rule, native guided filter/radius 8, morphology, six thresholds, cross-validation folds and scoring. The existing optimized head alone transforms frozen patch vectors into unnormalized 70-D embeddings; clustering, temperature and naming are recomputed on each representation. No training or outcome-dependent choice. The stored P1 head was trained on 16 of these patients. All patients informed development.

Stage A seal 1b94aac9a851229fa4db58fda219de53370f6fd5eb676c2bf8915f9c7c977a6f, zero mask opens. Stage B verified all 2341 CT masks against the Round 12 registry and reproduced the frozen comparator from its pooled counts. External generalization is unverified.
