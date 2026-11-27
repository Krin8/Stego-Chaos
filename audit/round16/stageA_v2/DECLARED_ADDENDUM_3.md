# Round 16 correction addendum 3

Recorded UTC: 2026-11-10T22:47:56.017602+00:00

This addendum authorizes correction and resealing of Stage A only, with zero DEV, TEST and MRI label opens. Earlier files, declarations, original Stage A seal and outputs remain read-only. No training, downloads or installs. MRI, EAGLE and EiCue remain paused. Stage B and historical TEST-label inventory require separate approval.

Confirmed defect: stageA_run.py:211 filters N1 candidates by `asgn == c`. Frozen N1 in audit/naming/stage_a.py:11 and :57–58 instead ranks all eligible body patches for every center. audit/naming/EXECUTION_NOTES.md records that this same assignment-membership defect was corrected once previously in the CHAOS run after a cluster had only 13 assigned body patches.

No parameter, grid, declaration, fold, seed, naming rule or scoring change is authorized. The 13/15 spleen abstention count describes the superseded v1 run only. V1 and all 90 v1 regression masks are marked superseded by a new record here; no earlier artifact will be modified or deleted.

First perform a static fidelity audit of HU window, body mask, crop, resize, normalization, feature tap, K-means settings, N1 and N2/N3 against the frozen naming code and declared AMOS adaptations. If any deviation other than the known N1 candidate filter appears, STOP and report before code changes or extraction.

If that gate passes: reuse the frozen N1 code verbatim/imported, recording its hash. Require exact CHAOS inductive seed0 patch-list/naming parity, all 180 AMOS clusters matching the frozen all-body candidate computation, and the synthetic 13-assigned-patches edge test. Then rerun raw-input Stage A, reproduce unchanged features/centers/fits or explain every difference, regenerate the five named regression slices, compare all naming decisions without labels, seal and verify v2. No Stage B.

Large files only ~/stego_scratch/round16_v2; check free space before every unit and stop below 15 GiB preserving partial outputs. Small audit records under audit/round16/stageA_v2.
