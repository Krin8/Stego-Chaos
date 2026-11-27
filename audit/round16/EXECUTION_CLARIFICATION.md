# Round 16 execution clarification before full feature extraction

Recorded UTC: 2026-11-10T20:52:00Z. The original DECLARED.md, Round 16 DECLARED_AMENDMENT.md and Round15 split remain unchanged. The 20-slice run was explicitly timing-only; it produced no cached feature artifacts and did not affect configuration choices.

Fold assignment was made label-free from Round15 metadata groups: sort group IDs, permute with NumPy RandomState(20261111), assign groups round-robin to folds 0-4, never split a group. Exact case membership is in scratch fold_membership.json; SHA256 recorded in FOLD_MEMBERSHIP.sha256 before extraction.

For the declared 1,000,000 body-patch subsample, a patch is eligible when its center, transformed through the recorded 5%-margin square crop and rounded with floor(v+0.5), lies inside the exact N2 body mask: native HU > -500, binary opening by disk radius 5, largest 8-connected component, then hole filling. This uses no labels. The 1M eligible patch vectors are sampled uniformly without replacement across every-third slices of the outer-training fold with NumPy Generator(PCG64(20261111+1000*fold)); the same sampled vectors train all K values. KMeans uses frozen baseline settings n_init=3, max_iter=100, tol=1e-4, Lloyd, k-means++, copy_x=False, random_state equal to the fold sample seed. Temperature uses the median nearest/second-nearest squared-distance gap over that same 1M training sample divided by log(4), floor 1e-6.

No label is opened in Stage A. All run outputs, including this clarification and fold assignment, are hash-audited.
