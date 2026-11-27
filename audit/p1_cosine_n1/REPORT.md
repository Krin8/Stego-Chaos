# N1 naming with P1 cosine cluster scores

Every third slice on the 128 AMOS CT development cases. The primary comparison uses the two prespecified K values, the original optimized P1 head and the sealed spherical K-means centres. For each held-out case, its fold named exactly one cluster per organ using crops from the other four folds. Each cluster used the 200 highest-cosine eligible body patches. The N1 crop encoder, crop and resize routines, and CT liver and spleen text vectors were reused from the frozen pipeline. The ranking used population z-scores per prompt.

Hard assigns each patch to the centre with the highest cosine similarity. Soft converts cosine scores to memberships with the label-free CHAOS-fit margin temperature, then uses the named cluster’s membership and the P1 F1 chain at 0.30. The 3D row adds the largest 26-connected component across the sampled slices. Scores are mean case IoU in percent from native pixels.

| K | Readout | Liver IoU (%) | Spleen IoU (%) |
|---:|---|---:|---:|
| 8 | N1 hard | 65.1356 | 3.8931 |
| 8 | N1 F1 | 77.8450 | 0.1579 |
| 8 | N1 F1+3D | 78.0378 | 0.0183 |
| 8 | Prior prompt-mask majority + 3D | 67.9761 | 0.8183 |
| 32 | N1 hard | 65.0236 | 5.1926 |
| 32 | N1 F1 | 77.9479 | 6.5503 |
| 32 | N1 F1+3D | 78.2410 | 5.6991 |
| 32 | Prior prompt-mask majority + 3D | 67.8812 | 5.8305 |
| — | Direct prompts + F1 + 3D | 80.1700 | 59.0361 |

## N1 winners (IDs indexed from zero)

| Fold | K=8 liver | K=8 spleen | K=32 liver | K=32 spleen |
|---|---:|---:|---:|---:|
| 0 | 1 | 0 | 1 | 14 |
| 1 | 1 | 1 | 1 | 14 |
| 2 | 1 | 1 | 1 | 14 |
| 3 | 1 | 1 | 1 | 14 |
| 4 | 1 | 1 | 1 | 14 |

## Comparisons on the same sampled slices

N1 soft + F1 + 3D versus prior cosine cluster voting with cleanup. This compares whole readouts; it changes the naming and the mask construction. The 99% paired intervals use 10,000 case resamples, seed 20261124.
- K=8 liver: +10.062 points [+9.492, +10.645].
- K=8 spleen: -0.800 points [-1.578, -0.236].
- K=32 liver: +10.360 points [+9.593, +11.095].
- K=32 spleen: -0.131 points [-2.685, +2.378].

All predictions were sealed before derived DEV targets were opened. Target reads are logged by case. This is an exploratory development comparison; results for other K values, other thresholds, all axial slices and the locked test set are unmeasured here.
