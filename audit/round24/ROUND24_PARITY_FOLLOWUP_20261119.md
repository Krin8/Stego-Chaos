# Round 24 parity follow-up — 2026-11-19

## Outcome

The user authorized investigation/correction of the Stage A soft-score parity discrepancy. Before code changes, `DECLARED_ADDENDUM_5.md` was written and hashed (`29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059`). It authorized an image-only diagnosis and a v2 soft-score rerun, with labels closed and a stop on any further exact-parity failure.

The v1 discrepancy was reported as fold 0 / W / `amos_0206` / batch 0 / K=32 / chunk beginning at feature row 8. Focused CPU replays using the frozen features, centers and hard map showed zero disagreements for rows 8–11; the full 101-row case replay with batch size 4 also showed zero disagreements. The exact four-row forward-path replay likewise showed zero disagreements. These targeted checks did not reproduce the failure.

The v2 runner was changed to use the exact `cluster_map_readout.kmeans_assign` helper for the hard argmin and the same distance expression as the frozen map path, without an explicit reduction dtype. It then reran the full N-dense soft-score Stage A into a separate v2 scratch directory, preserving v1. The full rerun again stopped at the same location: fold 0 / W / `amos_0206` / batch 0 / K=32 / chunk starting at row 8. Therefore the correction did not resolve the failure, and the root cause remains UNRESOLVED.

## Preserved state

- The original v1 partial outputs and `NDENSE_SOFT_SCORES_STOP_MANIFEST.json` remain untouched.
- The v2 run produced per-case soft maps through `amos_0204` in fold 0/W and left incomplete files for `amos_0206`; no fold-arm index or v2 soft-score manifest was sealed. The v2 partials are not eligible for any result.
- The candidate training seal, cluster maps, N1 rankings, N2 geometry and N1/N2/N3/N-dense choice records remain as previously sealed.
- At the stop, available scratch was approximately 43.1 GiB and total elapsed wall time was approximately 26.2 hours of the approved 48-hour cap.

## Label-use ledger

Stage A label opens: 0. TEST features/labels opened: 0. MRI opened: 0. Stage B has not started.

## Stop rule

Per `DECLARED_ADDENDUM_5.md`, work stopped after exact parity failed again following the authorized correction. No further code changes, map generation, labels or Stage B actions were performed. Further work requires a new declared authorization because the corrected Stage A rerun did not pass the parity gate.
