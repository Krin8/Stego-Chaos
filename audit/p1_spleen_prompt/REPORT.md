# Patch-prompt spleen naming on the original optimized P1

Applied the CHAOS seed-0 optimized head and its saved train16 K=8 centres to 6,768 sampled CT slices from 128 AMOS development cases. Inference used the nonlinear branch without output normalization. The 768-dimensional AMOS B12 tokens came from the every-third-slice fp16 cache and were promoted to float32 for P1. Checkpoint and centre digests were verified. No refit or new training took place.

For each slice, the 15-word BiomedCLIP prompt readout scored each patch. Within each occupied P1 cluster, the word with the highest mean patch probability supplied its name. Multiple clusters could receive the spleen name. Naming used only the CT data and frozen prompt embeddings. The previous liver output was outside this evaluation.

Spleen won in at least one cluster on 3,760 of 6,768 slices and in no cluster on 3,008 slices. This is a count across all sampled slices, including slices without a spleen annotation.

| Spleen readout | Patient-mean spleen IoU (%) |
|---|---:|
| Hard union of P1 clusters named spleen | 1.1232 |
| P1 membership in the named clusters + original P1 refinement at 0.30 | 0.9962 |
| 80% direct shifted prompt + 20% P1 cluster score + F1 | 51.1120 |
| Same blend + largest 3D component on the sampled stack | 52.5339 |
| Direct prompt + F1 (matched Round 26 control) | 55.6973 |
| Direct prompt + F1 + same 3D cleanup (matched Round 26 control) | 59.0361 |

The hybrid uses the pre-existing Round 18 fold thresholds and fixed 80/20 weighting. Those thresholds reflect earlier label-assisted development. Scores pool native pixels within each case and weight cases equally. Each case contributes every third axial slice. Predictions and per-slice naming decisions were sealed before scoring against derived development targets. Locked TEST and MRI opens were zero. No independent external performance or all-slice result is inferred.
