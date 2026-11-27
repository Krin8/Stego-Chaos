# Round 24 prelaunch report

**Status: STOP before training.** The amended loss preflight and timing completed without label access or optimizer steps. The final-normalization initialization check failed its declared tolerance, all sampled negative pairs had no attractive coefficients, and the full run-time projection is incomplete because snapshot readouts and input I/O were not timed.

## Declaration and amendment

- `DECLARED.md` SHA-256: `c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037` (unchanged).
- `DECLARED_AMENDMENT_1.md` SHA-256: `c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b`.
- Prelaunch manifest SHA-256: `51a359119d43663b487452c3367331af6bd639358961ad37cf046209cfab8757`.

## Positive and negative pairs

The original loader selects a kNN partner at [`train_segmentation.py:99-101`](../../src_eagle/train_segmentation.py:99). The vendor correspondence forward originally formed its positive from the partner’s augmented view versus the partner (`modules.py:328-329`), while negatives compare the anchor with permuted anchors (`modules.py:337-343`). That original positive is **not** STEGO’s anchor-to-neighbour positive.

The approved amendment changes only the positive arguments to **anchor versus its different-case kNN neighbour**. It matches the anchor-to-neighbour positive form. The partner already occupies the second image view; replacing the augmented-neighbour positive does not add a forward pass. This preflight timed two views per batch. The existing trainer still constructs three views at `train_segmentation.py:101`, so the future Round24 trainer must use a Round24-local adapter that follows the amended pair rule.

`CorrespondenceLoss.helper` contains the teacher affinity, student affinity, shift calculation, clamp, and their product (`modules.py:258-284`). It has no separate self or augmentation loss. `id_loss` is a separate method and is not called by `CorrespondenceLoss.forward`. The existing `EagleObjective` wrapper also adds eigen, ObjNCE, and cluster-probe terms (`src_eagle/loss.py:40-60`); it cannot be used unchanged for this declaration’s correspondence-only objective. No project source was changed.

## Parity and initialization

| Check | Result |
|---|---|
| Frozen Round16 cluster IDs and N3 soft maps | **1,920/1,920 bitwise matches**: 5 folds × 3 K values × 128 cases. |
| Naming records | 15/15 fold/K records agree between the saved index and per-fit naming outputs. This checks record consistency; it did **not** independently recompute N1/N2 rankings. |
| Pre-normalization `T + R(K) == T` | **Pass**, bitwise, on the tested W and R samples. |
| After final normalization, max absolute difference from cached T | **Fail**. W: `0.0001540184`; R: `0.0001749396`; declared maximum: `0.000001`. |

The residual is exactly zero. The difference comes from applying the head’s final L2 normalization to the fp16-cached token tensor: that stored tensor is not exactly unit length after conversion back to float32. No tolerance or architecture was changed. This failed gate blocks training. Independent fresh N1/N2 candidate-ranking parity remains **UNVERIFIED**.

## Label-free affinity preflight

Quantile order in every vector is **min, 1st, 10th, 50th, 90th, 99th percentile, max**. Affinities are dimensionless; teacher A values include the declared pointwise spatial centering. Eight fixed anchor slices and their eight sampled neighbours were used per arm, from fold-0 training cases. Each negative arm used five recorded random anchor permutations.

| Arm | Teacher A, positive | Teacher A, random negative | Student C, positive | Student C, random negative |
|---|---|---|---|---|
| W (whole frame) | `[-0.06660, 0.11022, 0.26088, 0.53937, 0.84590, 0.97483, 1.34629]` | `[-0.11162, 0.07704, 0.26235, 0.51146, 0.78821, 0.92603, 1.33413]` | `[0.01010, 0.10219, 0.28039, 0.61110, 0.89243, 0.97002, 0.99951]` | `[-0.01450, 0.08188, 0.25483, 0.54158, 0.83947, 0.95231, 0.99950]` |
| R (ROI) | `[-0.06208, 0.10205, 0.26151, 0.50549, 0.81085, 0.94646, 1.29626]` | `[-0.10338, 0.08913, 0.25861, 0.50323, 0.78639, 0.92248, 1.28259]` | `[-0.00237, 0.08444, 0.34494, 0.65269, 0.79965, 0.88204, 0.99827]` | `[-0.01030, 0.07080, 0.31144, 0.57125, 0.74746, 0.84267, 0.99865]` |

| Arm | Mean A positive | Mean A negative | Positive shift | Five negative shifts | Positive entries with `A > shift` | Negative entries with `A > shift` |
|---|---:|---:|---:|---|---:|---:|
| W | 0.54767 | 0.51968 | 0.04445 | `[3.66946, 3.76258, 3.68175, 3.80489, 3.69671]` | 99.77% | **0% in every draw** |
| R | 0.52484 | 0.51622 | 0.08430 | `[3.69106, 3.72202, 3.73885, 3.72979, 3.73417]` | 99.28% | **0% in every draw** |

The negative shift is roughly 3.7, while the largest sampled negative A is 1.33 (W) and 1.28 (R). Therefore **the negative term is attractive-free in both arms**: every sampled negative coefficient is non-attractive, so this preflight gives no evidence that the negative term attracts any negative pair. Do not add another loss arm without approval.

## Same-case neighbour measurement

The original candidate list was measured over 5,192 every-third-slice descriptors per arm. The amended neighbour candidate list excludes the anchor’s case entirely.

| Arm | Original top-30 candidates from same case | Original first-7 candidates from same case | Seed-0 random draw from original first 7, same case | Amended candidates from same case |
|---|---:|---:|---:|---:|
| W | 19.38% | 52.80% | 53.31% | 0% |
| R | 20.57% | 52.22% | 52.56% | 0% |

The exact sampled anchor-neighbour pairs and negative permutations are in `PREFLIGHT_W.json` and `PREFLIGHT_R.json`.

## Timing and projection

| Arm | 20-batch time | Seconds/batch | Device | Optimizer steps |
|---|---:|---:|---|---:|
| W | 39.664 s | 1.9832 s | MPS | 0 |
| R | 39.922 s | 1.9961 s | MPS | 0 |

The measured training-only projection is **5.53 hours** for 1,000 batches × 5 folds × 2 arms. Using the timed per-image view cost as a compute-only upper bound, the 20,186 all-slice DEV images add about **0.70 hours** for both arms. That gives a **6.22-hour subtotal**, leaving 5.78 hours of the 12-hour limit for all snapshot K-means/naming/F1 readouts, input I/O and preprocessing. Those remaining components were not timed, so the total run is **not yet verified to fit within 12 hours**.

## Label-use ledger

- Stage A and prelaunch label opens: **0**.
- Mask files opened: **0**.
- DEV, held-out, TEST and MRI labels opened: **0** in every category.
- Test features read: **0**.
- Optimizer steps: **0**.
- Image and feature inputs were restricted to fold-0 training cases; the local feature cache metadata hashes matched for all 102 fit cases.

## Remaining blockers and UNVERIFIED items

- The declared `1e-6` post-normalization initialization tolerance fails for both feature arms. Do not train unless this gate is resolved by a user-approved declaration/architecture change.
- The existing `EagleObjective` includes undeclared eigen, ObjNCE and probe losses; the existing training loader also makes three views. A Round24-local correspondence-only amended adapter is required before any training launch.
- Negative pairs have zero attractive entries in this sample for both W and R; no added loss arm was tested or approved.
- Fresh N1/N2 candidate-ranking recomputation was not performed; naming parity above is record consistency only.
- Snapshot readout and archive I/O/preprocessing times were not measured; the complete 12-hour projection remains **UNVERIFIED**.
- No training, model selection, label scoring, validation scoring, or efficacy result was produced.

## Stop point

The amended affinity and timing preflight is complete. **No optimizer step was taken.** Training remains stopped pending your decision on the failed initialization gate and the Round24-local correspondence-only trainer path. The machine-readable results, input hashes, command log, label ledger and manifest are in this folder.
