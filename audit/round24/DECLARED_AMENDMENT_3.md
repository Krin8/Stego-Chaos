# Round 24 Amendment 3 — exhaustive stored-map parity criterion

Declared 2026-11-19 before exhaustive map enumeration. Earlier declaration
hashes remain immutable:

- `DECLARED.md`: `c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037`
- `DECLARED_AMENDMENT_1.md`: `c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b`
- `DECLARED_ADDENDUM_5.md`: `29eba6f796b448c6cbf22510d3b4685e9fcd182fd6963c0f8fc61194a6498059`
- `DECLARED_AMENDMENT_2.md`: `dadd9420958f8b2a23560ed75fc993289bb0a3548dd003afc8fcc2dfc7c575f7`

No retraining, K-means refit, label opens, TEST/MRI access, or modification of
sealed training, cluster-ID, naming, or N-dense choice artifacts is allowed.
Run CPU-only and record device, dtype, library versions, helper hash, and input
hashes in each enumeration receipt. Keep scratch at or above 15 GiB. The
effective total cap is 48 hours from the original Round 24 start; the original
session file's 24-hour value is superseded by the prior user approval.

## Stored-map parity rule

Enumerate every sealed cluster-ID map across all folds, feature arms, cases,
snapshots/batches, and K values, and all patch rows. Recompute assignments
with the imported `audit.round24.cluster_map_readout.kmeans_assign` helper on
CPU using the sealed feature cache and fit centers. The stored sealed ID is
authoritative for hard assignment, naming, and L1; the helper's returned
distance matrix is the sole source for N-dense soft scores.

For each patch whose helper ID differs from the stored ID, compute float64
squared distances to the stored-ID center and helper-ID center from the same
float32 code vector and float32 centers converted to float64. Define the
relative gap as `(larger_distance - smaller_distance) / smaller_distance`.
Treat a disagreement as an allowed near-tie only when its gap is strictly
less than `1e-4`. Record every such exception with fold, arm, batch, K, case,
row, patch index, both IDs, both distances, and gap. Report exception count
and denominator over all patches and maximum gap. If any disagreement has
gap `>= 1e-4`, any distance cannot be recomputed, any input hash fails, or any
map is missing, stop: do not regenerate soft scores or supersede partials.

Only if the full enumeration satisfies the rule, regenerate all N-dense
soft-score maps with the corrected one-call scorer, leaving the previous
1,224 complete partial maps and 18 incomplete files byte-for-byte unchanged
and marked superseded/excluded. Seal and verify the complete Stage A outputs,
including the exception table. Stop after the seal; Stage B remains gated by
separate user approval.

Record runtime projection before enumeration. If the projection exceeds the
remaining 48-hour cap, stop and report instead of starting. Label-use ledger
must show zero DEV, TEST, and MRI label opens.
