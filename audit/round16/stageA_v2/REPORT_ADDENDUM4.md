# Round16 Stage A v2: Addendum4 parity status

**BLOCKED before the raw-input AMOS rerun and scientific v2 seal.** No test has failed. Full required tests(a),(e),(f) remain incomplete because 339 parity-image inputs are online-only:316 CHAOS train DICOMs and23 PNGs used by the frozen global crop batch list. Files were checked by stat flags only and not downloaded. Paths: ONLINE_ONLY_REQUIRED_PARITY.txt.

Addendum4 SHA-256: `b8b8b0ab8953d1bb05322369bb4b086af550fff1c868074c78ff77e75bd98307`. Original declaration, amendment, Addendum2 and v1 manifest hashes were verified unchanged against the original audit receipt. Addendum3 remains untouched. V1 supersession remains a new record only, including all90 regression masks; old13/15 spleen abstentions are not v2 evidence.

| Gate | Result | Producer/evidence |
|---|---|---|
| Empty body |0/6768 DEV every-third slices; frozen raise-on-empty behavior required|EMPTY_BODY_CHECK.json (initial recorded Python command)|
| a CHAOS saved candidates |PASS: all8 lists,1600 distance/image/patch tuples exact, max distance error0; fresh N1 naming decision recomputation still pending|parity_cached.py; CHAOS_CACHED_PARITY.json|
| b AMOS candidates |PASS: all180 clusters across15 fits match the frozen comparison producer exactly, including distances; original diagnostic comparison flags/counts reproduced|parity_amos_candidates.py; AMOS_CANDIDATE_PARITY.json|
| c Sparse assigned cluster |PASS:13 assigned patches still yield200 candidates from300 eligible patches|parity_cached.py; SYNTHETIC_PARITY.json|
| d v2 regression samples |NOT RUN; required after successful rerun. All90 v1 samples remain superseded by record only|V1_SUPERSEDED.json|
| e N1 batching/z-score comparison |BLOCKED:23 original global-batching PNGs online-only; no replacement batching silently substituted|REQUIRED_PARITY_AVAILABILITY.json|
| f N2 raw fidelity |PARTIAL: saved-geometry accumulation reproduces all8 cluster statistics and winner2 exactly; raw reconstruction and float32 centres match on8/8 local slices, max error0. Full1869-image reconstruction blocked by316 DICOMs|CHAOS_CACHED_PARITY.json; parity_geometry_sample.py; GEOMETRY_SAMPLE_PARITY.json|
| g Feature parity |PASS:8/8 raw CHAOS slices; window/PNG, body box, resize wrapper and fp16 features exact, max error0; 17.55s including setup|parity_features.py; FEATURE_PARITY.json|
| h Cutoff tie ordering |PASS:900 tied synthetic candidates over3 images; same200 as full frozen sorting|parity_cached.py; SYNTHETIC_PARITY.json|

Verbatim-source reuse and hashes are recorded in the per-test JSON files. Frozen N1 candidate sorting and N2 geometry are reused via AST extraction, not rewritten. The full AMOS v2 runner, full cross-prompt output and regenerated metadata caches have not been produced yet. No v2 names, scores or naming differences are claimed. Gate b required 276.33s; eight-slice feature verification required 17.55s; AMOS extraction and fit times remain NOT RUN.

Free scratch capacity at this checkpoint: 31.688GiB; floor15GiB. Recorded in FREE_SPACE_ADDENDUM4.jsonl and test outputs. Large parity lists are under `/Users/navneetbavineni/stego_scratch/round16_v2`, never in Drive. The initial feature-test import failed because its temporary directory was outside allowed outputs; it was retried with TMPDIR in authorized scratch before any feature computation. Both attempt logs and STARTUP_NOTE.md are retained; no scientific setting changed.

## Label-use ledger
DEV0; TEST0; MRI0. No masks, training, downloads, Stage B, historical TEST-label inventory, or earlier-artifact modifications. This report's evidence manifest is an audit receipt, **not a Stage A v2 prediction seal**.

## Remaining UNVERIFIED
Full N1 scoring/naming and per-case-vs-global z-score parity; full raw N2 reconstruction; complete v2 AMOS metadata, raw feature rerun and K-means reproduction; full cross-prompt ranking; v1-v2 names and abstentions; new90 regression masks; final v2 seal. No segmentation scoring is authorized here.

To unblock: make the339 image files in ONLINE_ONLY_REQUIRED_PARITY.txt local through Drive, outside this no-download task. Resume the incomplete parity gates only; retain completed test evidence. Do not start the rerun until all required gates pass. Stage B remains separately gated.
