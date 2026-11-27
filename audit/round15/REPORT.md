# Round 15 — amended liver and spleen setup

Liver is primary; spleen is reported separately. No other organ. AMOS documentation IDs: liver 6; spleen 1. Verified directly from the archive dataset.json documentation member; no label member opened.

The 80 TEST and 128 DEVELOPMENT lists and original declaration hashes are unchanged. Split construction was organ-independent and preceded all Round 15 label reads (zero). Historical Round 13/14 decoded volumes include spleen labels; the user confirms spleen was never scored or analysed. Those 40 cases remain DEVELOPMENT.

Feature plan: B12 every third slice over whole DEVELOPMENT volumes, 6768 slices, 7.59 GiB payload. Scratch: `/private/tmp/stego_round15_scratch` (planned; not created). Required: 36.00 GiB. Immediately free: 47.97 GiB. Capacity gate: PASS at this check; recheck before extraction. No extraction or inference performed.

All figures and split details below are prior setup metadata, retained for traceability. Organ-specific feature caches are unnecessary: both organs reuse the same B12 tokens. Any prior liver-only scope/design statement below is superseded by amendment 2; a joint or separate development-selection objective remains to be declared before optimization. Zero label opens in Round 15. Ask user before any inference.

# Round 15 setup

CT cases: 300. 512x512 pool: 208. Locked size-shift: 92. DEVELOPMENT: 128; TEST: 80. The 40 previously opened cases are development-only.

True patient identity is UNVERIFIED. Exact metadata groups remain in one split. Missing metadata cannot establish independent patients. Previously opened means documented opens; absence from logs is not proof against unrecorded access.

## Split counts by site/scanner

| Site | Scanner | Split | Cases |
|---|---|---|---:|
| center | Aquilion ONE | DEVELOPMENT | 66 |
| center | Aquilion ONE | TEST | 41 |
| center | Brilliance16 | TEST | 1 |
| people | SOMATOM Force | DEVELOPMENT | 62 |
| people | SOMATOM Force | TEST | 38 |

## B12 cache plan

| Split | Sampling | Slices | GiB payload |
|---|---|---:|---:|
| DEVELOPMENT | all slices | 20186 | 22.64 |
| DEVELOPMENT | every third whole-volume slice | 6768 | 7.59 |
| TEST | all slices | 12704 | 14.25 |
| TEST | every third whole-volume slice | 4260 | 4.78 |

Recommend every third slice over the whole DEVELOPMENT volume for the initial feature-cache plan (offset zero); full-volume inference/scoring must later cover the declared scoring scope. Organ-bearing range is unavailable without label use; no margin or organ-based slice selection is applied. Payload estimates exclude images, intermediate arrays, copies and k-means working memory. No features generated. Test remains locked.

## CHAOS-to-AMOS transfer, development history

| Arm | Mean liver IoU % | Mean Dice % |
|---|---:|---:|
| A1 | 78.382 | 87.684 |
| A2 | 75.127 | 85.447 |
| A3 | 76.205 | 86.141 |
| A4 | 79.231 | 88.195 |
| A5 | 77.938 | 87.175 |

## Declared future design

Liver only. Reselect K, CT window, thresholds and naming rules on DEVELOPMENT only. Five outer group folds, four inner group folds, seed 20261111; all learned components fitted inside training folds. Exact candidate grids require a hashed amendment before future inference. No CV executed. CHAOS transfer baseline preserved.

## Disk and access

User approved reclaimable important-use capacity for setup; measured previously 368.77 GB (74.41 GB immediately free). Recheck before extraction. Only small metadata outputs created; no large scratch files or copy needed. Zero label opens; zero MRI prediction opens.

## UNVERIFIED

True patient identity; unrecorded historical label access; complete all-round access-log inventory beyond documented Round13/14; future exact candidate grids; synthetic scorer regression (planned only); local availability of future volume inputs; feature working-memory overhead. Metadata CSV has no dimensions or spacing: those fields reuse saved Round13 headers. No external pixels or labels read.

Setup artifacts are written. Ask user before any inference.
