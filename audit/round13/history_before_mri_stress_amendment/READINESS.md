# Round 13 readiness

**NOT READY — stopped at the documentation/provenance gate, before external pixels.** No external evaluation was run. The eventual evaluation status is “external, single run”; current status is readiness preparation, blocked. Label-free inference with label-assisted development choices.

## Declarations

Both documents were written and hashed before the first external documentation read, at `2026-11-04T09:27:27.934812+00:00`:
- FROZEN_EXTERNAL.md SHA256 `c8a6cb3693e64316756bbb33f327a39632cac8148dae16dec737aa8dec5303d4`
- DECLARED_EXTERNAL.md SHA256 `c0f01f88cf1b68f7d24cda26f9bfde73a70f22f6be972e1ef27a5b0d7f8ae3cf`
- Declaration manifest SHA256 `d43fe18a73bc214f3c201199053c62543dad94dda6d0cf5816e4cee719660889`

The declarations contain all five CT and three MRI arms, fixed settings, all-axial primary slice policy, label-defined secondary range, absent-organ handling, empty-slice FP reporting, bootstrap95/10000/seed20261104, CT sample seed20261104 and the runtime-only n40/30/20 rule. No thresholds or prompts were changed after inspection. The freeze is a method contract; A1's all20 fitted assets are NOT yet materialized or hash-verified for external execution.

## Cohort roots and provenance

CT and MRI are mixed under the same root:
`/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO/external_data/amos22/extracted/amos22`

Public-label split directories are imagesTr/labelsTr and imagesVa/labelsVa. Test image contents were never opened. Source `https://zenodo.org/records/7262581`, DOI `10.5281/zenodo.7262581`. Local download request calls this v2; extracted dataset.json calls its internal release `1.0 01/05/2022`. Both are recorded rather than silently treating them as identical version strings.

The prior download verification at `2026-11-01T01:44:41.031566+00:00` recorded:
- Archive size `24234336519` bytes (current stat matches official metadata).
- Official/prior verified MD5 `67717b2a483ac0744c89c3016b7aaef7`.
- Prior archive SHA256 `d2fbf2c31abba9824d183f05741ce187b17905b8cca64d1078eabf1ba96775c2`.
- Metadata CSV recomputed MD5 `524fdc33d32ca06b37ae4b5ff4ddf5f4` matches the downloaded official record.

No archive content was read or rehashed: it includes labels. These archive digests are historical evidence, not a fresh content-verification claim. No per-file extraction verification record was located. Exact extracted-image equality to that archive is UNVERIFIED. Source records support an official download, not a demonstrated preprocessed mirror; this does not prove the extracted files are unchanged. Full evidence and source-document hashes: COHORT_PROVENANCE.json.

## Path-only census

| Public split | Documented cases | Image/label paths both present | Online-only image files | Online-only label paths (stat only) |
|---|---:|---:|---:|---:|
| Training | 240 | 240 | 7 | 7 |
| Validation | 120 | 120 | 7 | 6 |

Producer: metadata_census.py; per-case output PUBLIC_CASE_PATH_CENSUS.json. These are mixed-modality **case counts**, not confirmed unique-patient counts or eligible sequence counts. The 240 test entries were excluded without opening their image/header/label contents. The online-only README was not opened. Online-only image paths are in ONLINE_ONLY_IMAGES.txt; label paths are in ONLINE_ONLY_LABEL_PATHS_STAT_ONLY.txt. Label downloads are not needed for readiness.

The official metadata CSV columns contain no sequence/weighting/phase/fat-suppression field. dataset.json has only a global CT modality value. Therefore T1 in-phase/T2 fat-suppressed eligibility and the >=10-patient rule cannot be established. CT case routing also remains unverified until authoritative case documentation is available. This does not assert that no eligible MRI exists.

Licence conflict: the local official Zenodo record states `cc-by-4.0`; extracted dataset.json states `CC-BY-SA 4.0`. No legal conclusion was inferred and no network lookup occurred. Documented organ IDs are liver6/right kidney2/left kidney3/spleen1/background0; these were read from the documentation, not masks. Laterality/annotation completeness still need documentation confirmation.

## Checklist

| Step | Status | Evidence / remaining work |
|---|---|---|
| 0: fixed contract and pre-read hash | COMPLETE | FROZEN_EXTERNAL.md, DECLARED_EXTERNAL.md, DECLARATION_MANIFEST.json |
| 1: local roots/census/source records | PARTIAL | metadata_census.py, COHORT_PROVENANCE.json; extracted-image identity and licence unresolved |
| 2: label documentation and MRI routing | BLOCKED | mapping IDs documented; sequence route, completeness and unique-patient eligibility unknown |
| 3: converter + synthetic label/orientation regression | NOT RUN | halted by the user's prior provenance/sequence gate; existing Round11 tools inspected only |
| 4: image-only montages and CT HU/scaling check | NOT RUN | zero external pixels or image headers opened |
| 5: same-entry CHAOS timing of all arms | NOT RUN | stopped before execution; no CT n selected, no runtime estimate invented |
| A1/A4 all20 CHAOS fit assets | PENDING | preserve exact Round12 procedure; no new fit run during this stopped readiness check |
| External case list lock | PENDING | seed declared; eligibility and runtime gates must pass first |
| External evaluation | NOT AUTHORIZED / NOT RUN | ask user separately after readiness passes |

The fixed timing plan is three whole CHAOS patient IDs1,2,3 **per modality**, to exercise all corresponding arms. This interpretation of “3 CHAOS patients” was declared before timing; no timing has happened. CT sample size will use only measured runtime and metadata dimensions, never scores or appearance. No <10 count was inferred from missing sequence metadata.

## Label-use ledger

| Access class | Content opens |
|---|---:|
| External segmentation labels | 0 |
| External image pixels | 0 |
| External image headers | 0 |
| External archives | 0 |
| CHAOS ground-truth masks | 0 |

External documents and acquisition metadata were read; every document path and digest is recorded. Mask availability used filesystem stat only. No model runs, scores, external-derived changes, network requests, installs or downloads occurred. LABEL_USE_LEDGER.json distinguishes the manual metadata precheck and guarded census. No false claim that Stage A predictions have been sealed: there are none.

## UNVERIFIED

- Per-case CT/MRI routing and T1 in-phase/T2 fat-suppressed identification; unique patients, organ completeness and >=10 eligible patients.
- Which licence terms govern this release and use; exact extracted-image identity versus the original archive.
- CT HU units/scaling and geometry; MRI signal-unit compatibility, orientation and 512-native CT compatibility. Image statistics can support HU plausibility but cannot prove physical units alone.
- New external adapter end-to-end and synthetic conversion regression; A1 all20 centers, naming, prototypes and temperature identities.
- Per-arm full-patient runtime, CT n40/30/20 choice, locked external case list.
- All external metrics, performance and execution. No data have been scored.

The source methods remain frozen; blockers require documentation, availability and checks, not tuning. See NEEDS_DOCUMENTATION.md for the exact requested material. Final output identity is in MANIFEST.json and MANIFEST.sha256 (written last, excluding those two self-referential files).
