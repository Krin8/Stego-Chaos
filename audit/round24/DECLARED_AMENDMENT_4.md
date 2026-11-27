# Round 24 Amendment 4 — deterministic hard-map regeneration

This amendment is written before any Amendment 4 computation. It leaves
`DECLARED.md`, Amendments 1–3, Addendum 5, and all earlier sealed artifacts
unchanged.

## Status of Amendment 3

The Amendment 3 parity gate **FAILED as declared**: the relative float64 gap
was `2.8636e-4`, greater than the unchanged `1e-4` allowance, at fold 0 / W /
batch 1000 / K=16 / `amos_0356` / row 45 / patch 454. No tolerance has been
changed or raised. The original sealed hard cluster-ID maps were generated
under an unrecorded numerical environment. They remain on record as superseded
v1 and will not be deleted.

## Authorized deterministic regeneration

Regenerate all 23,040 hard cluster-ID maps from the existing sealed code
tensors, sealed checkpoints, and sealed K-means centers. Do not retrain, refit
K-means, or change checkpoints, centers, or training artifacts. Use CPU
float32 and the imported `audit.round24.cluster_map_readout.kmeans_assign`
function as the single assignment path. Record the function hash, device,
dtypes, Python/NumPy/PyTorch versions, and normalized code-tensor hash in every
map receipt. For trained snapshots, recompute code tensors from the sealed
checkpoints on CPU. A seeded 2% map sample must be rerun and compare bitwise.

## Re-derivation and comparisons

Re-derive N2 geometry, N3 decisions, and fold-local N-dense choices using the
declared rules and the regenerated maps. Verify whether N1 depends on
assignments; if it does, rederive it as well. Compare regenerated maps with
v1, reporting by arm/snapshot/K mismatch count, rate, and maximum float64
relative gap, plus every naming choice that changes. Compare head-off batch 0
with Round 16 v2 in the same way. These comparisons are descriptive; no
tolerance or pass/fail criterion is added.

Regenerate every N-dense soft-score map using one imported helper call for
assignment and distances. Its argmin must equal the regenerated hard map for
every patch, bitwise; stop on any failure. Mark the earlier 1,224 partial maps
and 18 incomplete files superseded without modifying or deleting them.

## Operational limits and stop rule

No DEV, TEST, or MRI label may be opened. Check scratch space before each
unit and stop below 15 GiB. First estimate the remaining regeneration work.
Proceed only if its projection plus an 8-hour reserve for Stage B and
selected-head all-slice readouts fits within the remaining approved 48-hour
cap. If it does not fit, stop and request an extension. If it fits, complete
and verify the new Stage A v2 seal, then stop; Stage B requires separate
approval.
