# Round 25 — spleen naming comparison

Exploratory development result. All inference is on the sealed Round 18 global K-means cluster maps, using every-third CT slices from 128 AMOS DEVELOPMENT cases. No TEST or MRI inputs were opened.

Hungarian uses training-fold spleen and non-spleen labels to choose one cluster for spleen. N1 and N2 use only the frozen Round 18 prompt and anatomical cluster choices. Each method converts its chosen cluster's soft probability through the same fixed threshold-0.30 F1 chain.

## Patient-level results

IoU and Dice are pooled over sampled slices separately for each patient, then summarized across patients. SD is sample SD. The K=24/32 and naming methods use identical features, centres and assignments within each fold.

| K | Naming | n | Mean IoU (%) | SD IoU | Mean Dice (%) | SD Dice | Abstentions |
|---:|---|---:|---:|---:|---:|---:|---:|
| 24 | Hungarian (train-fold labels) | 128 | 4.13 | 6.98 | 7.16 | 11.68 | 0 |
| 24 | N1 only | 128 | 7.47 | 7.60 | 13.04 | 12.40 | 0 |
| 24 | N2 only | 128 | 0.00 | 0.01 | 0.00 | 0.03 | 0 |
| 32 | Hungarian (train-fold labels) | 128 | 11.83 | 19.01 | 16.92 | 25.38 | 0 |
| 32 | N1 only | 128 | 14.94 | 17.97 | 22.38 | 23.58 | 0 |
| 32 | N2 only | 128 | 0.01 | 0.03 | 0.01 | 0.06 | 0 |

## Fold means

| K | Naming | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---:|---|---:|---:|---:|---:|---:|
| 24 | Hungarian | 7.37 | 0.03 | 0.02 | 0.09 | 12.85 |
| 24 | N1 only | 7.37 | 8.82 | 0.00 | 8.07 | 12.85 |
| 24 | N2 only | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |
| 32 | Hungarian | 31.29 | 0.03 | 27.59 | 0.09 | 0.33 |
| 32 | N1 only | 31.29 | 9.26 | 27.59 | 6.73 | 0.01 |
| 32 | N2 only | 0.00 | 0.00 | 0.00 | 0.02 | 0.01 |

## Interpretation and limits

The Round 18 global K=24 and K=32 N3 baselines were empty on all 128 cases because N1 and N2 disagreed; their IoU was 0.00%. These tests remove that agreement gate for the N1-only and N2-only arms. Hungarian is a label-assisted comparison and maps only one cluster to spleen; it does not merge multiple spleen clusters. It is not directly comparable as a label-free method.

The fold-wise selected Hungarian cluster IDs are recorded in `mappings/`. Per-case scores are in `RESULTS.json`; every held-out prediction was saved and hashed before its derived target cache was decoded.

## Label-use ledger

Target-cache integrity checks: 128 cases; no target arrays were decoded during preflight. Value reads: 1152 fold-role accesses (training-fold confusion matrices and held-out scoring), covering DEVELOPMENT cases and every-third rows only. AMOS archive label members opened: 0; TEST labels/features: 0; MRI: 0. The input masks are existing Round 18 derived target caches, not newly opened archive labels.

Manifest SHA-256: `f35702939f36ff5d31e6d38e2aa9ba30ab80f5fccf4a1a8c743c6ffca64ea265`. Stage A manifest SHA-256: `c093bff8b891b2c19cd02dee198cf18101852c64d067cb95c64c9bf7aef75139`.

UNVERIFIED: performance on untouched patients; external-cohort transfer; whether anatomical spleen pixels split across several clusters beyond the single-cluster Hungarian limitation.
