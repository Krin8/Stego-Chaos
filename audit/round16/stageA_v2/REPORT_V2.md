# Round16 Stage A correction v2 — sealed and verified

Global scientific seal SHA-256: `9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69`. Stage B and the historical TEST-label ledger inventory are STOPPED pending separate approval. DEV, TEST and MRI label opens are all zero. No segmentation accuracy was measured.

## Outcome

All339 previously unavailable required parity files were local by filesystem stat flags. No downloads or installs were performed in this resume. Gates a,b,c,e,f,g,h passed; completed evidence was retained and hash-verified unchanged. Raw AMOS extraction, refitting, corrected naming, candidate maps and regression samples completed. The v1 manifest, its outputs and original declarations were not modified.

All128 DEV cases /6768 every-third slices reproduced v1 features, body membership, crop boxes, slice indices and image-member hashes exactly. All15 refits reproduced sample IDs, centre arrays and temperatures exactly. N2 geometry/raw-HU statistics and N1 float32 patch centres were regenerated from raw inputs; full prompt rankings are saved for each cluster and organ.

New v2 N3 results: liver accepted15/15; spleen accepted2/15 and abstained13/15. This13/15 is an independent v2 recomputation, not reuse of superseded v1 evidence. All30 organ-level N1/N2/N3 decision triples are unchanged versus v1. The corrected candidate lists and N2 metadata do not change these final cluster IDs; this is not evidence of better segmentation. No fit has a changed naming decision.

## Parity evidence

| Gate | Result | Evidence |
|---|---|---|
| a |1600 saved candidate tuples exact; fresh N1/N2/N3=C2/C2/C2; fresh z-score max difference0 | resumed_parity/N1_FRESH_DECISION_PARITY.json; CHAOS_CACHED_PARITY.json |
| b |180/180 frozen-reference cluster lists exact; regenerated v2 lists independently match them | AMOS_CANDIDATE_PARITY.json; rerun_records/REGENERATED_N1_LIST_VERIFICATION.json |
| c |13 assigned patches still receives200 candidates from all eligible body patches | SYNTHETIC_PARITY.json |
| d |5 named slices,90 masks regenerated; all90 replay bitwise | final_evidence/REGRESSION_REPLAY.json |
| e |max absolute z-score difference2.384185791015625e-6; all15 prompt winners identical | resumed_parity/N1_BATCH_PARITY.json |
| f |all1869 raw CHAOS training images: geometry/float32 centres exact; cluster stats, candidate set and C2 winner exact | resumed_parity/N2_FULL_PARITY.json |
| g |preserved eight-slice exact fp16 feature parity | FEATURE_PARITY.json |
| h |cross-cutoff ties exactly match frozen full-sort/truncate | SYNTHETIC_PARITY.json |

Empty N2 body-mask count in v1:0/6768. The frozen raise-on-empty behavior was retained; none triggered in v2. Source: EMPTY_BODY_CHECK.json and new feature-cache manifest. The additional deviations in the immutable DEVIATIONS.md are addressed by Addendum4 and the passed parity evidence; see DEVIATIONS_RESOLUTION.md.

## Naming, all fits

| Fold | K | Liver N1 / N2 / N3 | Spleen N1 / N2 / N3 | Change vs v1 |
|---|---|---|---|---|
| 0 | 8 | C6 / C6 / C6 | C3 / C5 / abstain | none |
| 0 | 12 | C6 / C6 / C6 | C1 / C5 / abstain | none |
| 0 | 16 | C5 / C5 / C5 | C9 / C0 / abstain | none |
| 1 | 8 | C3 / C3 / C3 | C1 / C0 / abstain | none |
| 1 | 12 | C8 / C8 / C8 | C7 / C6 / abstain | none |
| 1 | 16 | C8 / C8 / C8 | C3 / C3 / C3 | none |
| 2 | 8 | C7 / C7 / C7 | C0 / C4 / abstain | none |
| 2 | 12 | C4 / C4 / C4 | C6 / C1 / abstain | none |
| 2 | 16 | C2 / C2 / C2 | C10 / C11 / abstain | none |
| 3 | 8 | C3 / C3 / C3 | C0 / C5 / abstain | none |
| 3 | 12 | C6 / C6 / C6 | C5 / C0 / abstain | none |
| 3 | 16 | C4 / C4 / C4 | C10 / C11 / abstain | none |
| 4 | 8 | C3 / C3 / C3 | C5 / C7 / abstain | none |
| 4 | 12 | C5 / C5 / C5 | C6 / C3 / abstain | none |
| 4 | 16 | C3 / C3 / C3 | C13 / C13 / C13 | none |

Source: final_evidence/NAMING_DECISIONS.json and V1_V2_NAMING_DIFF.json. Complete z-scores, cosine similarities, all15 prompt rankings, nearest200 candidates and float32-derived N2 statistics are in the scratch naming records referenced by the global manifest.

## Timings and storage

Measured extraction case-time sum: 1305.059s (21.75min). K-means fit-time sum: 456.015s (7.60min). Naming fit-time sum: 1373.462s (22.89min). Candidate-map phase:207.020s; regression generation:2.201s. These are producer-recorded phase/unit timings, not total chat elapsed time.

| Fold | K | Fresh fit seconds | Centres/temperature vs v1 |
|---|---|---|---|
| 0 | 8 | 28.439 | bitwise / exact |
| 0 | 12 | 39.346 | bitwise / exact |
| 0 | 16 | 36.211 | bitwise / exact |
| 1 | 8 | 19.928 | bitwise / exact |
| 1 | 12 | 29.769 | bitwise / exact |
| 1 | 16 | 42.027 | bitwise / exact |
| 2 | 8 | 20.647 | bitwise / exact |
| 2 | 12 | 33.031 | bitwise / exact |
| 2 | 16 | 32.677 | bitwise / exact |
| 3 | 8 | 20.096 | bitwise / exact |
| 3 | 12 | 29.826 | bitwise / exact |
| 3 | 16 | 40.740 | bitwise / exact |
| 4 | 8 | 16.898 | bitwise / exact |
| 4 | 12 | 29.084 | bitwise / exact |
| 4 | 16 | 37.296 | bitwise / exact |

Minimum logged free scratch space: 21.118GiB; stop threshold15GiB. Evidence-copy free space: 21.119GiB before, 21.115GiB after. Full log: final_evidence/FREE_SPACE.jsonl. Large files remain in `/Users/navneetbavineni/stego_scratch/round16_v2`; only evidence/manifests/reports were copied to Drive and verified by SHA-256.

## Regression samples

| Fold | Case | Native z |
|---|---|---|
| 0 | amos_0038 | 63 |
| 1 | amos_0006 | 48 |
| 2 | amos_0018 | 51 |
| 3 | amos_0021 | 63 |
| 4 | amos_0014 | 45 |

Each sample covers K8/12/16, liver/spleen and thresholds0.50/0.30/0.10:90 masks total. All v1 samples remain superseded and untouched. New filenames/hashes: final_evidence/REGRESSION_REPLAY.json.

## Sealed contents and hashes

Scientific output root: `/Users/navneetbavineni/stego_scratch/round16_v2/stageA`. Feature-cache root: `/Users/navneetbavineni/stego_scratch/round16_v2/features_third`. The global manifest verifies 4017 Stage A files and 768 cache files. It binds15 fits,5 sample-ID arrays,15 naming records,1920 candidate-map units,90 masks, regression replay, naming diff, sources and declarations. Per-file hashes are in final_evidence/stageA_manifest.json; relative output paths resolve under the scratch root, not the evidence-copy directory.

Full source/run ledger: final_evidence/STAGE_A_LABEL_USE_LEDGER.json. Its opened_read_paths field records the sealing process; earlier image sources are additionally recorded per case in the feature manifest and guarded archive allowlist. Parity producers retain their own read logs. No claim of a separate full operating-system syscall trace is made.

## Operational interruption/repair

A chat wait was interrupted, but extraction continued; no extraction unit was restarted. The first candidate-map attempt stopped before completing its first NPZ because the new input-archive guard also intercepted NPZ output members. The partial file was preserved outside the scientific seal. After that process exited, the guard was narrowed to allow only the three declared prediction-array members in the new scratch scores directory; a synthetic round-trip passed. Only the failed map-writing phase was restarted. Mathematical code, parameters, completed extraction/fits/naming and declarations were unchanged. Both source versions, the failed log, repair record and partial-file hash are retained. This occurred before the v2 global seal; no post-seal bug was found.

## Label-use ledger and boundaries

- DEV label opens:0. TEST label opens:0. MRI label/prediction opens:0.
- Archived member decoding was restricted to the128 DEV CT image members. No label member was decoded/opened/hashed.
- Historical TEST-label ledger inventory: not started. Stage B selection, label diagnostics and scoring: not started.
- No training, downloads, installs, parameter/grid/declaration changes or earlier-artifact edits.

## UNVERIFIED

- V2 liver/spleen IoU/Dice and performance changes: not measured; labels remain closed.
- Historical TEST-label-open inventory: separately gated and not performed.
- Stage B selection, all-slice inference and final OOF teacher masks: not performed.
- Google Drive server-side synchronization of the copied evidence: not verified. Local copied bytes/hashes verified.

Producers: rerun_v2.py, verify_rendered_v2.py, write_resume_report.py and resumed_parity/{check_availability,full_n2,n1_fresh,verify_gates}.py. Original completed gate producers remain unchanged in this directory.
