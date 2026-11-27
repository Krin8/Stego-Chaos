# Round 16 Stage A v2 — Addendum 4

Timestamp UTC: 2026-11-10T22:52:38.404757+00:00

User authorization: fidelity corrections only, following the Step 1 static-audit stop. Written before any new code change, extraction or data read in this task. Original declarations, Addendum 3, v1 seal and earlier outputs remain untouched. No parameter or grid changes; Stage B and the historical TEST-label ledger inventory remain stopped. DEV, TEST and MRI label opens must all be zero. No training, network, downloads or installs.

## Authorized fidelity fixes
1. N1 ranks ALL eligible body patches per centre, as frozen audit/naming/stage_a.py:11,57–58.
2. Use frozen dtype and distance arithmetic; full sort by (distance,image,patch), then truncate to 200. A partial-selection optimization is permitted only if it retains every candidate with distance <= the 200th value, then lexsorts and truncates. No argpartition cutoff.
3. Regenerate N2 metadata from raw inputs with frozen float32 geometry and raw-HU footprint means (frozen lines24,37–38). No fp16 N2 metadata. Features and saved soft scores remain fp16 as declared.
4. N1 patch centres use frozen float32 handling (lines25,33), not float64 reconstruction.
5. Import frozen functions or copy them verbatim with a recorded hash; do not rewrite their implementation.
6. Save full cross-prompt N1 rankings per cluster (frozen lines91–93), diagnostics only.

## Empty-body policy, fixed before inspection
Count slices with zero N2 body patches in v1 cached metadata. If zero, retain frozen raise-on-empty behavior and stop if it triggers. If positive, log each (case,z), skip it in N1/N2 and K-means training sampling, and output zero organ soft maps. STOP if skipped slices exceed 0.5% of DEV every-third slices. No labels used.

## Required gates before raw-input rerun
(a) Sealed CHAOS inductive K8 seed0: saved N1 patch lists and naming decisions reproduced bitwise.
(b) All15 AMOS fold/K fits: all180 cluster patch lists exactly match the frozen-output N1_CANDIDATE_COMPARISON.json/check_n1_candidates.py evidence.
(c) Synthetic cluster with only13 assigned body patches still receives200 eligible patches.
(d) Every v1 regression mask is superseded only by a new record; regenerate v2 samples amos_0038:z63, amos_0006:z48, amos_0018:z51, amos_0021:z63, amos_0014:z45.
(e) CHAOS N1 per-case vs frozen globally sorted batching: report maximum absolute z-score difference; winners identical.
(f) CHAOS N2 per-cluster area fraction, centroid and mean HU bitwise equal to frozen outputs; candidate set and winner identical.
(g) At least8 CHAOS slices: exact fp16 feature equality with sealed features, verifying resize, window, crop and tap.
(h) Synthetic distance ties across cutoff: list equals frozen full-sort/truncate output.
Stop and report on any failed prerequisite/test; do not proceed to rerun. Regression generation in(d) occurs during v2 generation, not before inputs are regenerated.

## Execution and seal
Only new output locations: audit/round16/stageA_v2 and ~/stego_scratch/round16_v2; all large outputs in scratch. Check free space before every unit; stop below15GiB, preserving partial outputs. Keep same folds, seeds, features, K-means parameters and liver-then-spleen rules. Before sealing verify unchanged features/centres/fits bitwise against v1 or explain every difference. Compare naming and abstentions without scores. Seal and verify all v2 artifacts; report hashes, static audit, tests(a–h), empty-body count/list, naming diff, timing, free-space log and UNVERIFIED. Then STOP. No label access or Stage B authorization is implied.
