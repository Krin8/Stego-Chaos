# Round 27 | STEGO-head-assisted K-means protocol

**Stopped at the mandatory trained B12 K=48 centre parity gate, fold 0.** The raw head-off control passed first. No trained-head segmentation score was produced.

## Frozen control, all native slices

From the hash-verified whole-frame K=48 cluster-ID files, we reconstructed the native-space confusion counts for all 128 development cases. Patient-mean pooled liver IoU was 53.079614% and spleen IoU was 21.051826%, within 0.01 percentage points of 53.08 and 21.05. The three-class one-to-one Hungarian mapping used the **evaluated fold’s own labels**, separately per fold, shared across every case and slice in the fold. These are retrospective alignment scores. FIRST_CHECK.json, MATCHING.csv and PER_CASE.csv contain the control results.

## Trained-centre discrepancy

We verified the existing seed-0 whole-frame checkpoints for all five folds against the Round 24 training seal. We compared its actual 1000-update fold-0 B12 fit with its head-off reference, using the centre hashes cited by the sealed v3 hard-map inventory. The two fits used the same million sampled patch IDs, seed and Lloyd settings. The fitted sample tensors had different hashes. Their centre arrays differed in 36,864 of 36,864 float32 coordinates across 48 centres. Maximum absolute coordinate difference was 0.519959066; mean absolute difference was 0.031221817. This tests exact stored arrays in their original order as specified. A coordinate difference alone gives no direction or size for an IoU change.

| Fold 0 B12 K48 | Sample tensor SHA-256 | Centre SHA-256 |
|---|---|---|
| Head off | f31ba9ba32518e0e22e7f2c0bcd917a1159d2c441ae636b8c995a7ee25b1ad8f | 56c31c86697989e1484118137a810329bd51884cd23707e31f0318b9048dedc1 |
| Trained head | 59c85fe24bd8a35d6c1427e8d87c74b92a3763283aaf0c6833035e741c364c60 | 4971d589ba0b6ea6a092e46e653cf5c7ff71d40a724cc1689e02bdbea46e6c5e |

Architecture, correspondence loss, optimizer, step count, fixed final-checkpoint rule, training-only case provenance and seeds are in DECLARED.md and CHECKPOINT_PROVENANCE.json. These checkpoints had already been trained independently on outer-training images. Round 27 performed zero new optimizer steps and no additional K-means fits. PARITY.json retains the full source receipts.

## Resources and access

The projection for the checks through the stop gate was 2–5 minutes. Each of three uncompressed fp16 feature caches for 20186 × 784 × 768 values would require 22.639 GiB, 67.917 GiB combined, excluding keys and outputs. No full caches were allocated. Minimum logged free capacity was 43.11 GiB. The comparison used 128 DEV label member opens solely for control matching and scoring; zero training-label opens, TEST opens and MRI opens.

## Unverified and future scope

The feature/K grid, primary outer-training-fitted mappings, trained U1/U2 IoU/Dice and mIoU, paired intervals, fragmentation, empty-slice errors and worst cases were not reached. Optional shifts were excluded in advance. Neither trained-head efficacy nor the full downstream runtime was established. The final all-128 refit and one-time TEST procedure are specified conditionally in DECLARED.md and were not executed. No final configuration was selected. The manifest digest is in MANIFEST.sha256.
