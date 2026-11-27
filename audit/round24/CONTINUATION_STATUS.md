# Round 24 continuation status

**State: stopped before candidate readouts and Stage B.** This is not a completed Round 24 evaluation.

## Sealed training

Seed 0 finished for both W and R across all five folds. The training seal records 60 declared checkpoint snapshots, all verified against their sidecars, with zero label opens. Training seal SHA-256: `79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d`. Declaration hashes remain the values listed in that seal.

## Readout timing checks (label-free)

| Operation | Measured timing | Extrapolation | Caveat |
|---|---:|---:|---|
| K-means, K=16, 1,000,000 frozen B12 patches, fold-0 sample IDs | 37.88 s | 180 fits at this rate ≈ 1.89 h | Proxy uses batch-zero frozen features. K=32/48 and trained-head iteration counts were not timed. |
| BiomedCLIP N1 crop encoding | 0.02277 s/crop on 512 crops | Up to 1,152,000 crop requests ≈ 7.28 h | This is the no-dedup upper bound. Repeated native patch crops can reduce the actual unique count. CPU execution. |
| Native F1 render | 0.01770 s/slice on 20 representative slices | 2,436,480 organ/candidate renders ≈ 11.98 h | Timing used image-only synthetic soft maps; actual guided-filter runtimes can vary. CPU execution. |

The recorded run began at 2026-11-18 00:44:14 UTC. At this checkpoint about 6.35 h had elapsed and about 17.65 h remained under the declared 24 h total cap; scratch had about 45 GiB free. The F1 projection alone consumes about 12 h of the remaining time. K-means, feature inference, N1 crop work, selection, scoring, and the selected all-slice inference are additional. The full declared workload therefore cannot be responsibly represented as fitting the remaining cap based on these measurements. No candidate prediction/readout was started, and no label was opened. Work stopped here rather than exceed the cap.

## Label-use ledger

- Training: labels opened = 0.
- Timing checks: labels opened = 0. Inputs were frozen feature caches, the declared fold-0 1M sample indices, 512 cached training-image crops, and 20 representative windowed training slices.
- Stage A candidate predictions: not started.
- Stage B selection/scoring: not started; DEV labels opened = 0.
- TEST features/labels and MRI: accessed = 0.

## Required authorization to resume

Round 24 needs either (a) a new declared runtime cap, or (b) a user-approved reduction to the candidate readout scope. No setting or arm has been selected, and no efficacy claim can be made from the training logs or timing proxies.

Timing evidence files: `READOUT_KMEANS_TIMING.json`, `READOUT_CROP_TIMING.json`, and `READOUT_F1_TIMING.json`. This status note does not seal any Round 24 candidate predictions.
