# Round 24 rerun resource-lifecycle amendment

This amendment is written before changing the new rerun runner. The original declarations, bug-fix rerun addendum, Stage A v2 seal, and Stage B v2 partial records remain unchanged.

## Observed issue

The Stage A rerun stopped at its existing 15 GiB guard when `shutil.disk_usage(~/stego_scratch/round24).free` reported 3.598651885 GiB before `case fold4_W_amos_0152`. After the process exited, the same scratch path reported 62 GiB available by both `df` and `shutil.disk_usage`. In the rerun copy, `feature_cache` and `window_cache` are populated across cases and retained for the entire fold/arm loop. Their cumulative memory/swap pressure is the leading explanation; its exact contribution to the observed APFS free-space swing is UNVERIFIED.

## Authorized repair

In the isolated rerun copy only, after each new case index and its sidecar are written, release the case's feature/window references and run garbage collection before the next case gate. Resumed case indexes continue to be hash-verified and skipped. This changes resource lifetime only: feature values, assignment helper, code/center dtypes, cluster IDs, v1 comparisons, paths, declarations, and all Stage A/B rules remain unchanged. The 15 GiB stop guard is not weakened. Keep prior partial outputs untouched and resume from verified per-case indexes.

Before Stage B may resume, complete and seal the rerun Stage A outputs, verify the new seal, fix the selection-sidecar variable shadowing in the new Stage B runner, and then use the same declared Stage B selection and scoring rules. No Stage A or Stage B rerun may open TEST or MRI labels.
