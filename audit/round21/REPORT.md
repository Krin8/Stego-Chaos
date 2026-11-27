# Round 21 — exploratory AMOS development

Scope: all native slices, per-case pooled pixels, 128 DEV cases. Reference S0 is Round20 B1. No method was adopted.

| Arm | Organ | IoU mean ± SD | Dice mean ± SD | Δ IoU vs S0 [99% CI] | Improved |
|---|---|---:|---:|---:|---:|
| S0 | liver | 80.76 ± 7.95 | 89.11 ± 5.53 | +0.00 [+0.00,+0.00] | 0/128 |
| S1_1 | liver | 46.67 ± 15.13 | 62.16 ± 14.49 | -34.09 [-37.55,-30.78] | 0/128 |
| S1_2 | liver | 46.89 ± 15.10 | 62.38 ± 14.41 | -33.87 [-37.31,-30.58] | 0/128 |
| S2_0 | liver | 46.89 ± 15.10 | 62.38 ± 14.41 | -33.87 [-37.31,-30.58] | 0/128 |
| S3_0 | liver | 46.89 ± 15.10 | 62.38 ± 14.41 | -33.87 [-37.31,-30.58] | 0/128 |
| S0 | spleen | 59.96 ± 17.87 | 73.09 ± 17.27 | +0.00 [+0.00,+0.00] | 0/128 |
| S1_1 | spleen | 25.79 ± 16.05 | 38.45 ± 20.43 | -34.17 [-37.84,-30.41] | 0/128 |
| S1_2 | spleen | 26.28 ± 16.22 | 39.02 ± 20.62 | -33.68 [-37.51,-29.78] | 1/128 |
| S2_0 | spleen | 26.28 ± 16.22 | 39.02 ± 20.62 | -33.68 [-37.51,-29.78] | 1/128 |
| S3_0 | spleen | 26.28 ± 16.22 | 39.02 ± 20.62 | -33.68 [-37.51,-29.78] | 1/128 |

## Decision checks

S1_1: spleen gain -34.17, CI lower -37.84, improved 0/128, liver delta -34.09; advances=False.
S1_2: spleen gain -33.68, CI lower -37.51, improved 1/128, liver delta -33.87; advances=False.
S2_0: spleen gain -33.68, CI lower -37.51, improved 1/128, liver delta -33.87; advances=False.
S3_0: spleen gain -33.68, CI lower -37.51, improved 1/128, liver delta -33.87; advances=False.

## Part A and Part C status

Component oracle, HU distributions, bounding-box FP distances, and failure-case tables remain UNVERIFIED in this run. The expanded vocabulary prompt arm is also UNVERIFIED: PROMPTS.json and its hash are sealed, but no new text embeddings were generated from cached V12 features.

## Label ledger

DEV labels opened: 128 unique cases for candidate scoring; repeated attempted scoring reads are retained in LABEL_ACCESS.jsonl. TEST: 0. MRI: 0.

The first patch-resolution scoring attempt is superseded by the V2 native-mask scoring. Its outputs are retained for audit and excluded from these tables.

## UNVERIFIED

External validity, true patient identity, Part A diagnostics, and Part C tissue-vocabulary results.
