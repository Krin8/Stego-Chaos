# Round 24 Amendment 2 — N-dense parity diagnosis

## Outcome

The specified historical failure is **not reproducible on the current CPU path**. Replaying fold 0 / W / `amos_0206` / batch 0 / K=32 / rows 8–11 compared 3,136 assignments: zero differed from the sealed map. Replaying all 101 rows of that case also found zero differences (79,184 patches). The historical stop record names row 8 but contains no mismatch IDs, count, distances, or traceback, so its exact offending patch cannot be recovered.

The independent-map parity gate nevertheless **fails**: the fixed-seed sample checked 64 complete K=32 batch-0 maps, and 5 maps each contain one patch whose current imported assignment differs from its sealed cluster ID. Those maps and all inputs were hash-verified. Per the declared stop rule, no soft-score resumption or Stage A seal was attempted. No labels were opened.

## Step 1 — path and failure-map diagnosis

| Property | Sealed hard-map path | N-dense soft-score path before this correction |
|---|---|---|
| Device policy | MPS if `torch.backends.mps.is_available()`, otherwise CPU; codes are copied back to NumPy before assignment (`cluster_map_readout.py:129, 207–218`). The device actually used by the earlier map-generation run was not recorded. | Same dynamic device policy; current diagnostic environment reports CPU, with MPS built but unavailable (`generate_ndense_soft_scores.py:69–70, 115–118`). Historical run device is not recorded. |
| Input and dtype | Cached fp16 tokens are cast to float32, normalized with `torch.nn.functional.normalize` over channels, then converted to NumPy float32 (`cluster_map_readout.py:206–213`). | Same cached fp16-to-float32 conversion and normalization; the old soft runner used chunks of 4 rows, while hard-map generation used chunks of 8 (`generate_ndense_soft_scores.py:107–118`; `cluster_map_readout.py:123, 194–213`). |
| Assignment | Imported helper `kmeans_assign`: float32 norm expansion, `d = maximum(0, xx + cc - 2*(x @ c.T))`, then NumPy `argmin` (`cluster_map_readout.py:113–120`). | Before the correction (source SHA-256 `dbfd35f88fc2d35708e946ab4c506fff05e7349fba0482bea8e4e938be649814`), the soft runner recomputed that expression locally and separately called the helper (`generate_ndense_soft_scores.py`, former lines 128–135). The corrected caller now uses one helper call and its returned distances (`generate_ndense_soft_scores.py:125–132`). |
| Tie rule | `numpy.argmin` selects the first minimum index. | Local `numpy.argmin` and imported helper both select the first minimum index. |

On the specified 3,136-patch failure chunk, the current CPU replay had zero disagreements, so there are no mismatching patch IDs or mismatch-specific distances to list. Its closest float64 top-two pair was row 11, patch `(y=27,x=8)`: cluster 10 distance `0.6701469057043383`, cluster 21 distance `0.6701483753034909`, relative gap `2.192950739730737e-6`. That is a near-tie, but it did not flip in this replay.

## Step 2 — exact imported assignment and sampled maps

The test used the imported `cluster_map_readout.kmeans_assign` on the current CPU/float32 path and compared full maps against the stored cluster IDs. For each sampled map, the soft-runner batch-of-4 and hard-runner batch-of-8 paths were both checked. Their normalized code tensors were identical in this current environment (`max abs delta = 0`); therefore batch grouping alone did not explain the five mismatches here.

| Check | Result |
|---|---:|
| Specified failure chunk | 0 / 3,136 mismatches |
| Full specified case | 0 / 79,184 mismatches |
| Deterministically sampled complete maps, seed 20261119 | 64 |
| Maps matching sealed cluster IDs | 59 / 64 |
| Mismatching sampled maps / patches | 5 maps / 5 patches |
| Direct local distance argmin vs imported helper on the five mismatches | identical |
| Repeated imported-helper calls on those patches | stable across 20 repeats |
| Input receipt checks for sample | feature, center, and map hashes matched for all 64 |

Float64 distances for the five sampled discrepancies (gap is `(larger-smaller)/smaller`):

| Fold / arm / case | Row, patch | Current ID / sealed ID | Current-ID distance | Sealed-ID distance | Relative gap |
|---|---:|---:|---:|---:|---:|
| 0 / R / `amos_0279` | 81 / 511 | 17 / 4 | 0.30787199284753686 | 0.30787335394921495 | 4.4209986933e-6 |
| 1 / R / `amos_0233` | 59 / 598 | 1 / 27 | 0.35446753973480927 | 0.35446794079276545 | 1.1314377516e-6 |
| 3 / R / `amos_0036` | 6 / 433 | 30 / 12 | 0.22752515271302565 | 0.22752614554053657 | 4.3635945261e-6 |
| 1 / W / `amos_0325` | 24 / 431 | 16 / 21 | 0.30677530496208427 | 0.30677448553533837 | 2.6711046209e-6 |
| 1 / R / `amos_0121` | 22 / 200 | 8 / 27 | 0.3910551761020423 | 0.3910546236844582 | 1.4126353472e-6 |

These very small gaps support a **near-tie sensitive to numerical-path differences**. The evidence does not prove whether the historical difference came from device, library/runtime, or a different normalized tensor: the earlier hard-map run did not record its actual device or normalized-code hash. The specified `amos_0206` failure itself remains unverified because its original mismatch details were not persisted.

## Step 3 — code correction

The imported `kmeans_assign` now has an optional `return_distances=True` mode. It computes the same distance matrix once, returns the original uint8 assignment plus that matrix, and preserves the old default return and arithmetic. The N-dense scorer now imports and calls this function once and consumes its returned distance matrix for softmax; it no longer recomputes distances locally. This is a scoring-code-only change. It does not modify any checkpoint, fit center, training record, hard cluster-ID map, N1/N2 result, or existing soft-score file.

On the patched function, returned distances select the returned IDs on the target and all 64 samples. However, the five sampled assignments still differ from the sealed maps on the current CPU path. Thus the duplicate distance calculation was removed, but the stored-map parity gate remains failed.

## Stop decision and preserved state

- **Stopped before resuming soft scores.** The required sample parity did not hold, so the 48-hour continuation was not launched.
- Original partial inventory remains unchanged: 1,224 complete soft-score maps were re-hash-verified; the 18 partial files remain excluded. No new soft scores were written by this amendment.
- No training, K-means refit, label open, Stage B scoring, TEST feature access, or MRI access occurred.
- At report time scratch had 43.87 GiB free (above the 15 GiB floor). Session elapsed was 27.81 hours under the user-approved 48-hour cap. At the observed initial throughput (68 case groups in about 3 minutes), the remaining 1,212 case groups would project to roughly 0.9 hours plus setup/sealing overhead, within the remaining cap. This projection does not authorize continuing past the failed parity gate.

## Label-use ledger

| Stage / source | Opens |
|---|---:|
| Stage A / DEV labels | 0 |
| TEST labels or features | 0 |
| MRI labels, predictions, or features | 0 |
| Data accessed | Hash-verified DEV feature caches, centers, hard cluster maps, existing soft-score files, manifests, and source code only |

## Hashes

| Item | SHA-256 |
|---|---|
| `DECLARED.md` (unchanged) | `c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037` |
| `DECLARED_AMENDMENT_1.md` (unchanged) | `c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b` |
| `DECLARED_ADDENDUM_5.md` (unchanged) | `29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059` |
| `DECLARED_AMENDMENT_2.md` | `dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7` |
| Diagnostic script | `eb79dd4549c00d253c580d71ac1d7c8926533c2c3b990775d4393acd6ee327fa` |
| Diagnostic output | `bb6c85f2be49ec5a1c890f4bbed3e715fe72ae6eb5cb0f0f22ca37b077e02cf6` |
| Modified assignment helper | `65f6d829de173c084c84599dcb5cea0e5162715b4f26c6f55e873eaa70c1998f` |
| Modified N-dense scorer | `f75fb913b892e6b5db20339169ad66a587b064f75d36755bb4076363012f63d2` |
| Existing stopped soft-score manifest (unchanged) | `f7b1f08ee8fe7827c0ed949415d8af2e4c1672bf9a2101747ee3eac826c29997` |

## UNVERIFIED

- The original stopped run's exact mismatch count, patch IDs, float64 distances, and traceback were not saved.
- The actual device and numerical library/runtime used when the sealed hard maps were generated were not recorded. Current diagnostics ran on CPU because MPS is unavailable in this execution environment.
- Near-tie numerical-path sensitivity is supported by five sampled discrepancies, but their historical cause cannot be attributed specifically to MPS, dtype conversion, or BLAS/runtime without reproducing the original map-generation environment.
- Stage A remains incomplete and unsealed; Stage B has not started.
