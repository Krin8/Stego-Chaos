# Cosine versus Euclidean P1 cluster voting

Every third axial slice, 6,768 slices from 128 AMOS CT development cases. Both organs use the original optimized P1 seed-0 head, strict per-slice cluster majority votes from the same direct-prompt F1 masks, native 512-pixel scoring and identical largest-3D-component cleanup. Cases are weighted equally after pooling pixels per case. The direct baseline reproduced exactly in both evaluations.

| K | Matched Euclidean liver | Matched Euclidean spleen | Cosine liver | Cosine spleen | Historical Euclidean liver | Historical Euclidean spleen |
|---|---:|---:|---:|---:|---:|---:|
| Direct control | 80.1700% | 59.0361% | 80.1700% | 59.0361% | 80.1700% | 59.0361% |
| 8 | 61.4554% | 1.8587% | 67.9761% | 0.8183% | 61.4557% | 3.6753% |
| 24 | 66.0116% | 8.1667% | 68.6032% | 14.5566% | 67.0264% | 10.2756% |
| 32 | 62.9235% | 7.2616% | 67.8812% | 5.8305% | 67.3134% | 15.0208% |
| 64 | 66.7839% | 11.6075% | 68.3559% | 12.1680% | 67.5501% | 17.9288% |
| 128 | 68.1246% | 20.9931% | 68.8768% | 22.1805% | 68.7389% | 25.1073% |
| 256 | 69.0125% | 26.6420% | 69.8502% | 30.1134% | 69.7913% | 32.7824% |
| 512 | 70.0474% | 32.5321% | 70.8352% | 37.8326% | 71.0380% | 38.3820% |
| 1024 | 71.0418% | 37.4705% | 71.5457% | 41.2515% | 71.9120% | 41.9894% |

## Out-of-fold comparison

K was selected on the other four folds. Shared K maximizes the weaker gain across organs. Separate K maximizes each organ independently. Paired bootstrap intervals compare cosine minus matched Euclidean, with 10,000 patient resamples and seed 20261124.

- shared, liver. Cosine 71.5457%, Euclidean 71.0418%. Difference +0.5039 points, 99% CI [+0.2755, +0.7459], improved on 87/128 cases.
- shared, spleen. Cosine 41.2515%, Euclidean 37.4705%. Difference +3.7810 points, 99% CI [+2.2893, +5.7619], improved on 97/128 cases.
- organ_specific, liver. Cosine 71.5457%, Euclidean 71.0418%. Difference +0.5039 points, 99% CI [+0.2755, +0.7459], improved on 87/128 cases.
- organ_specific, spleen. Cosine 41.2515%, Euclidean 37.4705%. Difference +3.7810 points, 99% CI [+2.2893, +5.7619], improved on 97/128 cases.

Fold choices in fold order 0–4:
- euclidean: shared [1024, 1024, 1024, 1024, 1024]; per-organ [liver, spleen] [[1024, 1024], [1024, 1024], [1024, 1024], [1024, 1024], [1024, 1024]].
- cosine: shared [1024, 1024, 1024, 1024, 1024]; per-organ [liver, spleen] [[1024, 1024], [1024, 1024], [1024, 1024], [1024, 1024], [1024, 1024]].

Both fits use identical CHAOS train16 patch indices, starting patch indices, minibatch orders and update budget. The Euclidean control was refitted because the historical K=8 centres used a different sample and the other historical fits used a different optimizer. Only the geometry changes in the matched comparison. Cosine uses direction-only patch codes and unit centres after every update. Patch vectors, centre norms and seals were checked. No head retraining. This experiment identifies performance for this clustering and voting readout, not for other naming rules or external datasets. DEV labels informed prior prompt thresholds and current K selection on other folds. Locked TEST and MRI were excluded. Each geometry logged 128 derived DEV target accesses after the joint prediction seal.
