# P1 trained head: true five-fold out-of-fold evaluation

## Result

Each of the 20 CHAOS CT patients was predicted by a newly trained P1 head that excluded that patient. The N2 cluster name and K=8 centers were also fitted using only that fold’s other 16 patients. The fixed threshold was 0.30; no threshold or mapping was selected using held-out labels. The reported score is for the refined F1 output; hard masks were sealed but not scored in this report.

| Output / metric | Native 512 primary | 224 secondary |
|---|---:|---:|
| Refined P1: patient-mean pooled liver IoU, mean ± sample SD [min–max] | 83.87% ± 2.81% [78.81%, 88.73%] | 83.87% ± 2.80% [78.82%, 88.73%] |
| Refined P1: patient-mean pooled liver Dice, mean ± sample SD [min–max] | 91.20% ± 1.67% [88.15%, 94.03%] | 91.20% ± 1.66% [88.16%, 94.03%] |
| Global pixel-pooled liver IoU / Dice | 83.80% / 91.18% | 83.80% / 91.18% |

Patient mean-slice metrics (arithmetic slice IoU/Dice first, then patient mean; mean ± sample SD):
| Metric | Native 512 | 224 |
|---|---:|---:|
| Liver Iou | 71.92% ± 6.64% | 71.92% ± 6.63% |
| Liver Dice | 78.88% ± 6.67% | 78.88% ± 6.67% |

## Per-patient refined F1 results

Pooled metrics aggregate pixels within each patient first. Mean-slice columns are shown separately and are not the primary result.

| Patient | Fold | Slices | Native IoU | Native Dice | 224 IoU | 224 Dice | Native mean-slice IoU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 93 | 87.35% | 93.25% | 87.34% | 93.24% | 80.46% |
| 2 | 5 | 81 | 87.51% | 93.34% | 87.58% | 93.38% | 73.41% |
| 5 | 5 | 95 | 86.50% | 92.76% | 86.47% | 92.74% | 80.24% |
| 6 | 5 | 82 | 83.64% | 91.09% | 83.63% | 91.09% | 77.58% |
| 8 | 3 | 98 | 79.46% | 88.56% | 79.53% | 88.60% | 66.56% |
| 10 | 4 | 107 | 83.40% | 90.95% | 83.38% | 90.94% | 70.87% |
| 14 | 5 | 93 | 80.60% | 89.26% | 80.61% | 89.26% | 60.18% |
| 16 | 1 | 89 | 86.51% | 92.77% | 86.44% | 92.72% | 81.83% |
| 18 | 4 | 106 | 81.72% | 89.94% | 81.70% | 89.93% | 76.38% |
| 19 | 4 | 90 | 80.71% | 89.32% | 80.71% | 89.32% | 77.23% |
| 21 | 1 | 170 | 88.73% | 94.03% | 88.73% | 94.03% | 76.15% |
| 22 | 2 | 101 | 86.53% | 92.78% | 86.46% | 92.74% | 75.57% |
| 23 | 2 | 180 | 85.23% | 92.03% | 85.27% | 92.05% | 68.55% |
| 24 | 1 | 96 | 81.24% | 89.65% | 81.27% | 89.67% | 64.33% |
| 25 | 1 | 118 | 78.81% | 88.15% | 78.82% | 88.16% | 64.94% |
| 26 | 2 | 107 | 83.46% | 90.98% | 83.46% | 90.99% | 64.00% |
| 27 | 3 | 182 | 84.45% | 91.57% | 84.39% | 91.54% | 66.48% |
| 28 | 4 | 102 | 83.31% | 90.90% | 83.39% | 90.94% | 79.50% |
| 29 | 3 | 154 | 83.95% | 91.27% | 83.94% | 91.27% | 66.60% |
| 30 | 3 | 197 | 84.32% | 91.49% | 84.33% | 91.50% | 67.45% |

## Fold-level summary

| Fold | Held-out patients | Train slices | Held-out slices | N2 liver cluster | All collapse checks healthy | Native patient-mean pooled IoU |
|---:|---|---:|---:|---:|---|---:|
| 1 | 16,21,24,25 | 1868 | 473 | C3 | yes | 83.82% ± 4.59% |
| 2 | 1,22,23,26 | 1860 | 481 | C2 | yes | 85.64% ± 1.70% |
| 3 | 8,27,29,30 | 1710 | 631 | C2 | yes | 83.05% ± 2.40% |
| 4 | 10,18,19,28 | 1936 | 405 | C1 | yes | 82.29% ± 1.30% |
| 5 | 2,5,6,14 | 1990 | 351 | C2 | yes | 84.56% ± 3.11% |

## Comparison with earlier P1 numbers

- Earlier descriptive all-20 result: **83.9818% ± 2.7652 IoU**. True OOF refined native result here is **83.8713% ± 2.8119**, a descriptive difference of **−0.11 percentage points**. These are not a paired comparison: this run trained five different fold-specific heads and centers, whereas the earlier score used one fixed model and a different fitting scope.
- Earlier **84.980% ± 1.832** figure was threshold cross-validation for a fixed checkpoint; its head was not held out from the threshold folds, so it was not model-training OOF. Do not interpret it as the same validation protocol.
- This is still a retrospective development-cohort estimate. The same 20 patients informed prior pipeline decisions, so it is not an untouched test result.

## Protocol and label use

- Five fixed folds from `audit/round9/AMENDED_FOLDS.json` (seed 20261015); each fold trained from scratch for 500 batches, seed 0, on its 16 fit patients. All 20 patients received exactly one prediction from a head trained without that patient.
- Frozen BiomedCLIP features; train-fold-only K=8 fit and N2 naming; F1 chain at the predeclared 0.30 threshold. No Hungarian matching, label-assisted mapping, or held-out threshold choice.
- Stage A read **0 masks**. The global Stage A seal covers all 2,341 unique predictions and verifies all fold/checkpoint/output hashes.
- Stage B opened each native mask row once for scoring. The detailed ledger with patient, slice ID, row, byte offset, row digest and purpose is `score_reads.jsonl` (2,341 entries). Native mask SHA-256 matched the earlier provenance digest.

## Fold training checks and hashes

| Fold | Checkpoint SHA-256 | Fold seal SHA-256 | Prediction seal SHA-256 |
|---:|---|---|---|
| 1 | `8d1f4d9373d41f72204a8420d98e4db53af157955807c5e310fc4e7f276bb988` | `6cccddd770c0e9e25b9bb1462b27e7de314b72d29564f5d75a3b7b845b994b67` | `d616cc80d722ba571ed37f50cb3930057598e44ae68cd3540a2a08b6044c00e9` |
| 2 | `8cd84ec7873eef1a06694fa4e7a225a5b45dc879729405f7f3837c21481d6001` | `5104b02fd622e70b596013f7371bd4c71aafd40c7a30975ca4bb134c1cc56cda` | `48c1c4d573310fa1bffae3b9b4840b76f6af22b4301ec9dc2630223bc8aefd6b` |
| 3 | `1fd294498fa4bd95e7919888dcea1e5aa010fdba74e7e7d1505e21bc580f6f54` | `26bd6a647f6a1199d348cc593dbed8be540a3493a98ca279a793c95a23d4539b` | `f65163707ea769a258b51d10ea90645e2b29849ffe959d75d07724a1caf85a47` |
| 4 | `2018543995a31e01e8a112818d3a54cc16a33dbae4070e842d1fcb29322155c5` | `e8431bd0a5fed69022c6a4c699ecb5961962189106fdaf5ffb73b018b087f96f` | `3197c74f31c9c254b9f57da57f012ac4d0f42436858dd26252408c7ab8bcc61e` |
| 5 | `c850e97d1d9f4073105b60e67bfb1a9492b66507973d09b49b870fc13408adcf` | `5a2fcf679e891c7465c7bbb320d245e49b0753b825dad1e0b8e62bce6a803a83` | `a274b57e7afca387d41df502c8e00837bf54908726e8d684c80e37058f4c1da1` |

- Protocol SHA-256: `9526b93e61d283155a372c5c4d6bc142d6e04f47176a40b635381906fdf08b11`.
- Global Stage A seal SHA-256: `0c954633d04c087750ede3a523f0225eae09bc3acab622dfc71f9a48d779fa00`.
- Global Stage A verified 2,341/2,341 unique sample IDs; `labels_read=0`.
- Scoring mask SHA-256: `6867155f8867ab8410f5e21ab7b3313cbfef9a2e285d7be15c6dc67b797de75c` (matches the prior manifest).
- Stage-B row ledger SHA-256: `eb6f154c3d438a243c617c97b9a286607d23bc9f6f15604ed123d7a033609234`.
- Stage-B metrics SHA-256: `afb05ebde258202313c3ecc2d329e9926d358840aec7248a676f3c7c53976706`.
- Training outputs use 500 batches per fold; scheduled collapse checks were all healthy in every fold (10 checks per fold).

## Scope note

The headline number is for **P1 trained head + fold-fit K-means/N2 naming + F1 refinement**, not for the head alone. It is a true model-level OOF evaluation on the available 20-patient cohort, but remains exploratory because the cohort has already informed development choices. An external cohort is needed for an unbiased generalization estimate.
