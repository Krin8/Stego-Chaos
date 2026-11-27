# Round 24 Amendment 3 — parity stop report

**Status: stopped at the declared parity gate. No N-dense soft-score maps were regenerated, no Stage A seal was issued, and Stage B was not started.**

## Declarations and execution

Amendment 3 SHA-256: `d6f91d328b6e9ea77487ae44ff9ec6a7aa98543f27b00fbbeb73c2f07dc34a1a` (matches the pre-run hash). Earlier declaration hashes were checked unchanged: DECLARED `c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037`, Amendment 1 `c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b`, Addendum 5 `29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059`, Amendment 2 `dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7`.

The audit used CPU, float32 helper inputs/centers and float64 direct-distance recomputation for mismatches. Python 3.14.0, NumPy 2.4.4, PyTorch 2.10.0; helper `audit.round24.cluster_map_readout.kmeans_assign`, SHA-256 `65f6d829de173c084c84599dcb5cea0e5162715b4f26c6f55e873eaa70c1998f`. Parity runner SHA-256: `114dcffd6594fa918b4f60e88927d5f7d200e8d365395db7673ad32d0dc5ba9f`.

Projection before the run was about 3–4 hours for enumeration and, only if parity passed, full score regeneration; available time was about 19.6 hours and scratch space about 43.5 GiB. At stop: elapsed 28.71 hours of the approved 48-hour cap; scratch free 43.49 GiB.

## Parity result

The scan completed 126 case receipts (2,268 complete maps) in fold 0 / W, then stopped on the first over-tolerance discrepancy in the next case. There are 23,040 declared maps and 955,100,160 total patch-assignment slots in the full scope. Before stopping, 94,058,048 helper assignments were compared (9.85% of the declared slots). The table contains 191 observed exceptions: 190 within-tolerance discrepancies from completed receipts and the first disallowed discrepancy. This is a minimum count, not a completed-scope rate: 191 / 955,100,160 = 0.0000200% observed across the full declared denominator, while only 9.85% of assignment slots were checked. The offending 8-row chunk was not exhaustively inspected after the stop.

| Fold | Arm | Batch | K | Case | Row | Patch | Stored ID | Helper ID | Stored distance (float64) | Helper distance (float64) | Relative gap | Result |
|---:|:---:|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| 0 | W | 1000 | 16 | amos_0356 | 45 | 454 | 8 | 0 | 1.1545207320028 | 1.15419021817805 | 0.000286359925379 | **STOP: >= 1e-4** |

The largest gap among the previously recorded allowed exceptions was 4.19745943012e-05. The largest observed gap was 0.000286359925379, exceeding the declared tolerance by 2.864x. The complete observed exception details, including every previously sealed receipt exception and the stopping exception, are in [CSV](ROUND24_AMENDMENT_3_OBSERVED_EXCEPTIONS.csv) and [JSONL](ROUND24_AMENDMENT_3_OBSERVED_EXCEPTIONS.jsonl).

**Cause:** this result does not establish the historical device as the cause. The known previous sample included sub-threshold disagreements consistent with numerical near-ties, but this exhaustive pass found a disagreement outside the declared tolerance. Historical device metadata remains unrecorded; a numerical explanation is plausible but unproven.

## N-dense maps and labels

N-dense soft-score regeneration was **not started** because the parity gate failed. The earlier 1,224 partial maps and 18 incomplete files remain untouched; they are not superseded by a successful regeneration. No hard cluster-ID maps, naming decisions, K-means centers, checkpoints or training artifacts were changed.

Label-use ledger: Stage A labels opened = 0; DEV = 0; TEST = 0; MRI = 0. The scan read only declared development images/features, cluster maps, centers and checkpoints.

## Hashes and UNVERIFIED

Stop manifest SHA-256: `f3bc3c97fbb02fc1f12c8c360cd7d21906af1d2a6cbb40fc8cf00ba330a83fa8`. Exception CSV SHA-256: `555866c5528ba3b3ab81d82dbf1de795bd219b7800cc92ae322cdae5ff39dd55`. Exception JSONL SHA-256: `4c33a294d8b74b7751bc6298f00f01f8b2a0388e41c2a0fa2a300585af78672f`. No global Stage A seal exists.

UNVERIFIED: (1) historical device/runtime that produced the stored maps; (2) whether the current over-tolerance discrepancy comes from device, dtype, arithmetic, code-path or another source; (3) any additional mismatches beyond the first over-tolerance point because the declared stop rule halted the scan; (4) full N-dense soft-score regeneration and any Stage B metrics.
