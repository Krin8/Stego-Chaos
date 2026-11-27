# Round 24 continuation stop — 2026-11-19

## Status

Seed-0 training, K-means fits, cluster-ID maps, N1 rankings, N2 geometry, and fold-local N1/N2/N3/N-dense choices are preserved. Stage A is **not complete or globally sealed**. Stage B has not started.

The N-dense soft-score pass stopped at its first declared parity failure: fold 0, W arm, `amos_0206`, batch 0, K=32, every-third row 8. The recomputed soft assignment argmin did not exactly match the already sealed hard cluster-ID map. Round 24 requires stopping on this kind of parity error, so no fix or additional candidate processing was attempted.

## Preserved evidence

- Training seal: `RUN24_TRAINING_SEAL.json`, SHA-256 `79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d`.
- Candidate cluster-ID map manifest: `CANDIDATE_CLUSTER_MAPS_PARTIAL_MANIFEST.json`; stage A remains marked incomplete.
- N1 rankings: `N1_RANKINGS.json`, SHA-256 `f6f3de72033c6a48cc5438f1175a0e733102c865b1c677211ce63ea6e75da460`.
- N2 geometry manifest: `N2_GEOMETRY_PARTIAL_MANIFEST.json`, SHA-256 `feb33c0fae310e211cf5d75f56a12d9c6acb238448df1fbdedb275676685963b`.
- Fold-local naming choices: `N1_N2_N3_ND_CHOICES.json`, SHA-256 `a720a13f0a4fb1c2e0df52e1094baff8208534898f5da4f159133500d58e9c54`.
- Soft-score partial-output inventory (not a seal): `NDENSE_SOFT_SCORES_STOP_MANIFEST.json`, SHA-256 `f7b1f08ee8fe7827c0ed949415d8af2e4c1672bf9a2101747ee3eac826c29997`.

The partial inventory records 1,224 individually hash-verified completed maps and 18 incomplete files from the failing case. These are diagnostic partials only and are excluded from any result. Scratch free space was 43.11 GiB; elapsed wall time was about 24.43 hours of the approved 48-hour cap.

## Label-use ledger

Stage A label opens: 0. TEST features/labels opened: 0. MRI opened: 0. Stage B has not started.

## Required next step

The hard/soft parity discrepancy must be investigated and resolved before Round 24 can proceed. Any corrected candidate generation would need to be rerun/sealed according to the declared parity and sealing rules. No label scoring has occurred.
