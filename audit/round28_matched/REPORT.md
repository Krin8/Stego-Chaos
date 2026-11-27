# Round 28 · Matched STEGO-head claim

**The primary claim is undetermined.** Round 24 v3 sealed all-slice whole-frame B12 head-off IDs for 384 fold/case/K combinations (128 held-out cases × 3 K). Matching Round 27 requires 1,920 combinations (5 folds × 128 cases × 3 K). All 1,536 missing combinations belong to outer-training cases. Stage A has these combinations on sampled slices only. The verified Stage B case receipts describe 20,186 native slices. We checked the Stage A map headers against each case’s every-third-slice count. No sealed head-off B11 or V12 arm was identified in the specified Round 24 v3 map set.

## A and B · Matched baseline and claim

Each outer fold has its own centres. Using a training case's map from another fold would mix different cluster dictionaries. Using the held-out labels to name the clusters would change the evaluation. The sealed inputs therefore cannot produce the requested all-slice training mappings, selected K, primary and secondary baseline scores, per-fold mIoU, paired intervals or either the absolute or relative 10% claim test. The prior frozen K48 result used evaluated-fold matching and does not resolve this comparison.

## C · P1 diagnostic

P1 K32, all native slices, 128 out-of-fold development cases. The table reports the mean patient IoU as a percentage. M-A fits a 16-class one-to-one assignment on training cases. M-D greedily assigns disjoint sets of clusters to two organs on the same training cases and maps the rest to background.

| Rendering | Liver M-A | Liver M-D | Change in points | Spleen M-A | Spleen M-D | Change in points |
|---|---:|---:|---:|---:|---:|---:|
| U1 nearest | 54.0126 | 56.2702 | +2.2576 | 12.7806 | 12.7806 | 0.0000 |
| U2 guided | 59.2227 | 61.1105 | +1.8878 | 15.1183 | 15.3870 | +0.2687 |

The more flexible assignment recovered some liver IoU. It gave the same mean spleen IoU on the primary rendering. This measures the specified greedy mapping and does not establish a universal clustering ceiling. P1_CASES.csv and MD_TRAIN_MAPS.json contain the case scores, Dice and fold-specific assignments. The head-off half of this diagnostic has the same missing inputs as Part A.

## D · Checkpoints and prospective cost

Round 27 used the final P1 checkpoint at 500 updates (batch 16, seed 0) for each of five folds. The update was fixed in advance. All five checkpoint directories contain final.pt only. The summed training-loop time was 0.832 hours. From a fresh start, retaining checkpoints at 100, 200, 300, 500 and 1000 requires 5,000 total updates; at the recorded rate the training loops would take approximately 1.66 hours, excluding data preparation and evaluation. Under the same three-K protocol, evaluating five snapshots across five folds entails 75 centre fits, plus rendering and fold-local selection. The saved 500-update results could replace 15 of those fits if reused. A full snapshot-arm wall time is UNVERIFIED; a training-only projection omits the substantial all-slice scoring cost.

## Ledger and verification

Round 28 opened zero label members (DEV, TEST and MRI). The P1 diagnostic reused existing development-label-derived Round 27 confusion counts. Its mapping was fitted separately per fold and rendering. TEST features and MRI predictions were not accessed. The pre-evaluation projection for the executable diagnostic and inventory was under five minutes. The six-hour cap was respected. MANIFEST.sha256 binds the report, declaration, executable analysis, inventory, ledger and diagnostic outputs.

## UNVERIFIED

The matched head-off effect, its paired uncertainty and the relative-gain sensitivity remain unmeasured. To finish them would require generating the missing outer-training all-slice assignments from each fold's sealed B12 centres and head-off features, or locating an additional seal covering them. The collected Round 24 v3 all-slice seal covers held-out cases only.
