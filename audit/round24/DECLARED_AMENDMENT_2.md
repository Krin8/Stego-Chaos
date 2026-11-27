# Round 24 amendment 2 — N-dense parity diagnosis and correction

Declared 2026-11-19, before any code change for this amendment. The original
`DECLARED.md` and `DECLARED_AMENDMENT_1.md` are immutable and their hashes must
remain, respectively:

- `DECLARED.md`: `c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037`
- `DECLARED_AMENDMENT_1.md`: `c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b`

No training, K-means refit, label access, or change to sealed training,
cluster-ID, N1, or N2 artifacts is authorized. DEV, TEST, and MRI label opens
remain zero. Scratch free space must remain at least 15 GiB. Existing partial
N-dense outputs are preserved.

## Diagnosis and parity test

First perform a read-only audit of the specified discrepancy:
fold 0, whole-frame arm W, `amos_0206`, batch 0, K=32, every-third row 8.
Report the count of differing patch assignments, each differing patch's
sealed and soft-path cluster IDs, squared float64 distances to those two
centres, and relative distance gap. Record each path's actual device, dtype,
function, arithmetic, and tie behavior from source and execution records.

Test whether the discrepancy is a device, dtype, or arithmetic near-tie by
re-evaluating the failure map and at least 50 deterministically sampled maps
(including other batch-0 K=32 maps) with the sealed assignment function's exact
device, dtype, arithmetic, and tie rule. Record all sample identities and
bitwise outcomes. No labels may be read.

## Authorized fix

The N-dense soft-score pass must import and call the exact assignment function
from `audit/round24/cluster_map_readout.py`. It must obtain the squared-distance
matrix from that same function invocation and use it for the soft score. The
soft-score path must not separately recompute distances. Preserve the existing
assignment expression and default return behavior so the hard-assignment
outputs remain unchanged; expose the already-computed distance matrix through
an explicit optional return from the imported function. Record a source diff
and hash for the modified helper and caller. Do not relax parity tolerances.

Before resuming, require the imported function to reproduce the sealed hard
cluster maps. If any sealed hard map fails, stop without superseding or
altering it. If the failure map and sampled maps pass, resume only N-dense
soft-score work from verified partials: retain the 1,224 hash-verified maps;
recompute the failing map and unfinished units; exclude the 18 incomplete
files. Do not alter any sealed training, cluster-ID, N1, or N2 artifact.

Before resuming, report the remaining-work projection against the existing
48-hour cap, using the recorded elapsed time (approximately 24.4 hours at
declaration) and measured throughput. If projected completion exceeds 48
hours, stop and ask the user. Otherwise complete the N-dense soft-score pass,
seal Stage A and verify every manifest/hash. Then stop; Stage B requires
separate approval.

The report must include the cause classification (near-tie from device/dtype/
arithmetic difference or other), diagnosis, parity sample, exact fix, resumed
work summary, hashes, scratch-space status, and a label-use ledger showing
zero label opens.
