# Round 24 training status

**Stopped at the declared 12-hour runtime gate.** The user authorized starting after the failed initialization check; Addendum 2 records that deviation without changing the original declarations. Only timing-only partial runs were produced: W, seed 0, fold 0, 20 updates; R, seed 0, fold 0, 20 updates. These are not declared snapshots and do not provide an efficacy result.

## Timing projection

| Work | Projection | Basis |
|---|---:|---|
| 10,000 training updates (5 folds × 2 arms × 1,000) | 5.85 h | measured W/R updates at 2.097/2.116 sec/update |
| Nonzero snapshot feature inference | 4.73 h | 338,400 images, 0.0496/0.0511 sec/image |
| Selected all-slice feature inference | 0.56 h | 40,372 images, same batch-16 timing |
| K-means fitting lower-bound estimate | 1.22 h | 165 fits × historical 26.53 sec K8 fit |
| **Minimum subtotal** | **12.36 h** | excludes naming, assignments, F1/B1 rendering, I/O and retry overhead |

The minimum subtotal is already above the 12-hour cap; K=16/32/48 fitting may take longer than the historical K=8 timing. No more training was started.

## Partial checkpoints

- W fold 0, seed 0, 20 updates: `~/stego_scratch/round24/runs/W_seed0/fold_0/partial_batch0020.pt`, SHA-256 `7fc0787f3ac20fa920a6a24a0b0cf5d6c4baf7d980644590bc9459e88c3a5a10`.
- R fold 0, seed 0, 20 updates: `~/stego_scratch/round24/runs/R_seed0/fold_0/partial_batch0020.pt`, SHA-256 `6ec219de22c7e92ea57327b214ad56188d2b5ac552dce9fb9c870404a613caef`.
- Both loss curves decreased over the 20 timing updates, but that is not a segmentation result.
- Scratch free space after this partial run: 46.92 GiB (15 GiB floor).

## Labels and scope

Labels/masks opened: **0**. No K-means snapshot readout, model selection, score, training-fold labels, held-out labels, TEST/MRI inputs, or seed 1. No full declared snapshot was produced.

## Known initialization deviation

The approved Addendum 2 permits the run to start despite the failed post-normalization gate: W max difference `0.0001540184`, R `0.0001749396` versus the original `1e-6` tolerance. This remains a failed check, not a pass. The sampled negative pairs also had zero attractive coefficients in preflight; the loss was not altered.

The complete projection, input hashes, partial outputs and run commands are indexed in `TRAINING_PROJECTION_UPDATED.json`, `RUN_INPUTS_FOLD0.json`, `TRAINING_STATUS.json`, and `TRAINING_MANIFEST.json`.
