# Round 24 Amendment 4 — Stage A report

**Status:** Stage A complete and hash-verified. Stage B has not started. This is an image-only implementation-fidelity correction; it is not a segmentation score or an evaluation result.

## Result

Amendment 3's declared parity gate failed at fold 0 / W / batch 1000 / K=16 / `amos_0356` / row 45 / patch 454: the relative distance gap was `2.8636e-4`, above the unchanged `1e-4` criterion. No tolerance was raised. Amendment 4 regenerated all hard cluster maps with one recorded deterministic assignment path on CPU float32, retaining the old maps as superseded v1.

The corrected run completed all 23,040 hard maps and all 23,040 N-dense soft-score maps. The soft scorer used one imported `kmeans_assign(code, centers, return_distances=True)` call and checked that the returned-distance argmin matched each regenerated hard ID before writing. No mismatch occurred. All 180 fits retained their N1/N2/N3/N-dense naming decisions; N1 rankings also stayed identical. Thus the numerical discrepancy changed a small number of patch assignments, but did not change a naming decision in this Stage A comparison.

## Parity and regenerated artifacts

| Check | Result |
|---|---|
| Hard maps regenerated | 23,040 / 23,040; uint8 IDs; CPU, float32 codes and centers |
| Soft maps regenerated | 23,040 / 23,040; float16; helper-distance argmin consistency passed for every map |
| Deterministic rerun | 461 / 461 maps bitwise equal; normalized code hashes equal; sample seed 20261119 |
| v1-to-v2 input identity | Features, centers, checkpoints and body metadata hashes unchanged for 23,040 / 23,040 pairs |
| v1-to-v2 assignment differences | 1,856 maps; 1,982 patch IDs out of 955,100,160 (`0.0002075%`) |
| Largest observed relative gap | `0.0045933062`, fold 1 / R / batch 300 / K=48 / `amos_0289`; no distance gap was uncomputable |
| Naming decisions | 0 changed among 180 fit records / 360 organ rows; all 180 N1 records and full rankings identical |
| Older soft partials | 1,224 complete and 18 incomplete files remain unchanged by hash; marked superseded |

The per-fit assignment comparison is in [ROUND24_AMENDMENT_4_V1_V2_DIFF_BY_FIT.csv](ROUND24_AMENDMENT_4_V1_V2_DIFF_BY_FIT.csv). Full naming decisions and their diff are in [ROUND24_AMENDMENT_4_NAMING_DECISIONS.csv](ROUND24_AMENDMENT_4_NAMING_DECISIONS.csv) and [ROUND24_AMENDMENT_4_NAMING_DIFF.json](ROUND24_AMENDMENT_4_NAMING_DIFF.json). The superseded partial-file inventory is [ROUND24_AMENDMENT_4_SUPERSEDED_PARTIAL_INVENTORY.json](ROUND24_AMENDMENT_4_SUPERSEDED_PARTIAL_INVENTORY.json).

## Fidelity/parity evidence

The previously sealed Round 16 Addendum 4 parity evidence was reused, not recomputed with labels:

| Test | Result |
|---|---|
| (a) CHAOS seed-0 N1 candidates and naming | Pass: frozen patch tuples/IDs exact; distance difference 0; fresh decision C2 matched |
| (b) AMOS candidate-list comparison | Pass: all 180 cluster comparisons preserved and hash-verified |
| (c) Sparse assigned-cluster edge case | Pass: 13 assigned patches still selects 200 from 300 eligible body patches |
| (d) Regression visualization samples | Regenerated for v2: `amos_0038` z=63, `amos_0006` z=48, `amos_0018` z=51, `amos_0021` z=63, `amos_0014` z=45 |
| (e) Per-case vs global N1 batching | Pass: maximum z-score difference `2.3841858e-6`; winners identical |
| (f) N2 reconstruction | Pass: all 1,869 training slices; geometry, float32 centers/statistics, candidate set and winner bitwise equal |
| (g) Feature parity | Pass: eight CHAOS slices exactly equal in fp16 |
| (h) Cutoff-tie ordering | Pass: frozen sort-then-truncate ordering reproduced |

The Round 16 records are [PARITY_REPORT.md](../round16/stageA_v2/resumed_parity/PARITY_REPORT.md), [CHAOS_CACHED_PARITY.json](../round16/stageA_v2/CHAOS_CACHED_PARITY.json), and [SYNTHETIC_PARITY.json](../round16/stageA_v2/SYNTHETIC_PARITY.json). The report states the precise scope of each preserved check; for example, the cached N2 statistic check alone did not reconstruct raw geometry, while the later full N2 parity report covers all 1,869 training slices.

## Environment, runtime, and storage

- Assignment helper SHA-256: `65f6d829de173c084c84599dcb5cea0e5162715b4f26c6f55e873eaa70c1998f`.
- Environment: CPU; float32 codes/centers; uint8 hard IDs; float16 soft scores; Python 3.14.0; NumPy 2.4.4; PyTorch 2.10.0; macOS 27.2.1 arm64.
- Elapsed wall time at completion: 35.121 hours of the 48-hour cap. The required 8-hour Stage B/all-slice reserve remains available.
- Scratch: `~/stego_scratch/round24`; 38.147 GiB free at final verification, above the 15 GiB floor.
- The pre-run projection was 6.15 hours for Stage A, plus the required 8-hour reserve; at the projection check, 19.293 hours remained in the cap.

## Label-use ledger

| Stage | DEV labels | TEST labels/features | MRI | Purpose |
|---|---:|---:|---:|---|
| Stage A | 0 | 0 | 0 | Image/features, deterministic map regeneration, naming, soft-map creation and sealing only |

No labels were read, opened, hashed, or used. No test data or MRI data were accessed. Stage B remains stopped pending separate user approval.

## Seal and declarations

Global Stage A seal: [ROUND24_AMENDMENT_4_STAGEA_SEAL.json](ROUND24_AMENDMENT_4_STAGEA_SEAL.json), SHA-256 `c858a453ba0b80b7edfad0c3e138468ee3d97166add1ad8b4fe1fd11f29ffeae`. The seal binds the declaration hashes, map-unit indexes, manifests, command log, verification results and reports listed in its artifact inventory. Independent final verification checked all 72 declaration/artifact/index entries and the seal sidecar; 72/72 matched.

The original v1 maps and the earlier partial soft maps were retained unchanged; v1 is superseded, not deleted. The declaration hashes are recorded in the global seal and were verified unchanged.

## UNVERIFIED

- A direct head-off patch-ID comparison against Round 16 Stage A v2 could not be performed: its saved inventory contains no patch-ID map arrays. No reconstruction or refit was substituted.
- The historical numerical device/environment that produced v1 is unrecorded. The observed near-tie gaps support a numerical-path explanation, but do not prove the historical cause.
