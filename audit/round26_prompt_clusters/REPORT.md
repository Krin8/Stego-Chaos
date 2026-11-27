# STEGO clustering with patch prompt naming on AMOS CT

128 development cases across five held-out folds. Each case contributes one IoU per organ, pooled over native 512 × 512 pixels on every third axial slice. Baseline scores and all 256 organ/case TP, FP and FN triplets reproduce Round 18 exactly.

| Pipeline | Liver IoU (%) | Spleen IoU (%) | Liver difference vs direct, pp [99% CI] | Spleen difference vs direct, pp [99% CI] |
|---|---:|---:|---:|---:|
| Direct shifted prompts + F1 | 79.4531 | 55.6973 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Frozen features + K32 + cluster prompt names | 62.4929 | 3.3053 | -16.96 [-18.16, -15.73] | -52.39 [-55.88, -48.72] |
| Trained STEGO + K32 + cluster prompt names | 29.7876 | 3.2477 | -49.67 [-51.70, -47.49] | -52.45 [-55.79, -48.68] |
| Frozen clusters + 80/20 prompt blend + F1 | 79.5913 | 51.7918 | +0.14 [-0.13, +0.44] | -3.91 [-5.31, -2.48] |
| STEGO clusters + 80/20 prompt blend + F1 | 78.8706 | 51.4584 | -0.58 [-0.91, -0.22] | -4.24 [-5.82, -2.68] |
| Direct shifted prompts + F1 + 3D cleanup | 80.1700 | 59.0361 | +0.72 [+0.42, +1.08] | +3.34 [+1.75, +4.86] |
| Frozen blend + F1 + 3D cleanup | 79.8685 | 53.5186 | +0.42 [+0.04, +0.87] | -2.18 [-4.31, -0.04] |
| STEGO blend + F1 + 3D cleanup | 79.1337 | 52.9167 | -0.32 [-0.76, +0.17] | -2.78 [-5.20, -0.42] |

## Effect of the trained head

Each row compares trained and frozen cluster assignments at the same K with identical naming and processing. Bootstrap intervals use 10,000 paired case resamples, seed 20261124.

| Matched pair | Liver difference (pp) [99% CI] | Spleen difference (pp) [99% CI] |
|---|---:|---:|
| Trained STEGO + K32 + cluster prompt names | -32.71 [-34.67, -30.72] | -0.06 [-0.94, +0.89] |
| STEGO clusters + 80/20 prompt blend + F1 | -0.72 [-0.88, -0.55] | -0.33 [-0.87, +0.19] |
| STEGO blend + F1 + 3D cleanup | -0.73 [-0.90, -0.57] | -0.60 [-1.47, +0.10] |

## Evaluation scope

The experiment uses the Round 24 seed-0 whole-image final (1000-batch) head and its fold-specific K32 maps from the Amendment 4 CPU assignment path. Source maps were verified against their receipts. The Round 24 selection sidecar incident affected that round’s later scoring. This experiment uses independent prediction and scoring code and takes no configuration from those selection files.

Each occupied cluster receives its highest-scoring word separately on each image, averaging the 15 frozen prompt probabilities across patches. Hard naming therefore allows several clusters per organ. In the secondary blend, each organ retains 80% of its original shifted patch probability plus 20% of the named cluster confidence. F1 uses the original fold-specific thresholds. Three-dimensional cleanup retains the largest 26-connected component in the stack of sampled slices. The experiment was exploratory, and the target was known before evaluation. All 128 prediction files for each processing stage were sealed before accessing the derived DEV masks. TEST and MRI accesses were zero.

DECLARED.md records the choices made before scoring. results.json gives aggregate figures and paired differences, per_case.json gives case-level counts, and label_reads.jsonl records each derived target read.
