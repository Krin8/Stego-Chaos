# Round 24 Amendment 4 execution details

This file fixes the only unspecified deterministic sampling detail before
Amendment 4 map computation begins. Amendment 4 and every earlier declaration
remain unchanged.

The 2% determinism check uses NumPy `default_rng(20261119)`. Construct the
complete 23,040-map universe in sorted tuple order
`(fold, arm, case, batch, K)`, draw 461 distinct tuple indices without
replacement, sort the selected tuples, then recompute each selected map from
its sealed checkpoint/code path and sealed centers. Compare the recomputed
uint8 array byte-for-byte with the newly regenerated map. The sample is drawn
before map regeneration and its full tuple list is sealed in the Stage A
manifest. This is an image-only, label-free repeatability check.

Scratch work remains under `~/stego_scratch/round24`; stop below 15 GiB or at
the existing 48-hour cap. Stage B remains separately gated.
