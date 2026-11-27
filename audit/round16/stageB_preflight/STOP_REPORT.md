# Round 16 Stage B prerequisite stop — post-seal N1 bug

The unchanged Stage A seal verifies, but its naming implementation does not follow frozen N1. Stage B selection, label access, and all-slice inference have not started. Earlier sealed artifacts have not been modified.

## Integrity checks

- Scratch and Drive copies: all 4,014 output digests match.
- Original declaration and amendment hashes match the prior seal.
- All 90 rendered regression masks reproduce exactly (0 differing pixels).
- User-approved additions were recorded before label access in DECLARED_ADDENDUM_2.md (SHA-256 bec38bbbba9255831985dde0fe419cff712ffc5b027d13d12728d37a29aa4a92).

## Confirmed implementation defect

Frozen N1 in audit/naming/stage_a.py:11 and :57–58 ranks ALL eligible body patches by distance to each center, regardless of hard assignment. Sealed stageA_support/stageA_run.py:211 instead filters `asgn == c` before taking nearest patches. This restriction was an implementation error in our Stage A runner, not a user-authorized method change.

Label-free recomputation of nearest-patch identifiers across all 15 fits found changed patch sets for **10 of 180 clusters**, spanning **10 of 15 fold/K fits**. There are 28 reference-patch memberships missing from the saved lists, summed across affected centers. Evidence: N1_CANDIDATE_COMPARISON.json, produced by check_n1_candidates.py. No embeddings, naming choices, soft scores, or predictions were overwritten by this diagnostic.

- Fold 0, K=8, C0: 2 of 200 reference patches missing.
- Fold 0, K=12, C2: 9 of 200 reference patches missing.
- Fold 1, K=8, C1: 1 of 200 reference patches missing.
- Fold 1, K=12, C9: 3 of 200 reference patches missing.
- Fold 2, K=8, C1: 1 of 200 reference patches missing.
- Fold 2, K=12, C10: 2 of 200 reference patches missing.
- Fold 2, K=16, C14: 4 of 200 reference patches missing.
- Fold 3, K=12, C8: 1 of 200 reference patches missing.
- Fold 4, K=8, C4: 3 of 200 reference patches missing.
- Fold 4, K=12, C11: 2 of 200 reference patches missing.

Whether correcting those patch lists changes N1 winners, N3 abstentions or IoU remains UNVERIFIED. The prior 13/15 spleen abstention count is a factual description of the affected sealed run, which crossed the declared failure threshold, but is not a verified outcome of the correctly implemented protocol. Do not use it to bypass the required correction. The planned dense-text spleen recommendation remains a recommendation only; no new arm was run.

## Required next action

Apply the declared post-seal bug policy: preserve this seal as superseded evidence, correct N1 candidate selection to use all eligible body patches with the frozen deterministic tie order, regenerate and reseal Stage A, and repeat Stage B verification/selection/scoring in order. Do not score the affected predictions. No parameter or grid change is required. Historical TEST-label ledger inventory remains pending and must pass before any label opens.

Label opens in this attempt: DEVELOPMENT 0, TEST 0, MRI 0. No training. No new IoU. Current free scratch space: 31.82 GiB.
