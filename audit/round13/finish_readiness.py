from pathlib import Path
import hashlib,json,datetime
OUT=Path(__file__).resolve().parent
p=json.loads((OUT/'COHORT_PROVENANCE.json').read_text());cases=json.loads((OUT/'PUBLIC_CASE_PATH_CENSUS.json').read_text());decl=json.loads((OUT/'DECLARATION_MANIFEST.json').read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for n,h in decl['files'].items():assert sha(OUT/n)==h,n
images=[x['image']['path'] for x in cases if x['image'].get('online_only')];labels=[x['public_label_path_only']['path'] for x in cases if x['public_label_path_only'].get('online_only')]
(OUT/'ONLINE_ONLY_IMAGES.txt').write_text('\n'.join(images)+'\n')
(OUT/'ONLINE_ONLY_LABEL_PATHS_STAT_ONLY.txt').write_text('\n'.join(labels)+'\n')
(OUT/'NEEDS_DOCUMENTATION.md').write_text('''# Documentation gate: stopped before pixels

The AMOS cohort is on disk, so NEEDS_COHORT.md is not applicable. Both modality roots point to the mixed archive extraction recorded in COHORT_PROVENANCE.json.

Required before resuming:
1. Make `external_data/amos22/extracted/amos22/readme.md` available offline using Drive. No download was attempted in this task.
2. Supply local authoritative case-to-modality and MRI sequence documentation identifying T1 in-phase and T2 fat-suppressed. The metadata CSV has no sequence column; the global `modality: {0: CT}` in dataset.json does not identify the MRI cases. Never infer MRI sequences from appearance or scanner model. Eligibility remains UNVERIFIED, not zero.
3. Resolve licence discrepancy: downloaded Zenodo record cc-by-4.0 versus extracted dataset.json CC-BY-SA4.0. Record which terms apply to the intended evaluation/publication.
4. Establish extracted image identity against the officially verified archive without opening labels. Archive MD5/SHA256 evidence is historical; no archive rehash or image content read occurred this round. Archive/member verification can be implemented for eligible image members only after routing is established; do not read labels to do it.

The user required STOP and ask if provenance or MRI sequence cannot be established. This stop precedes image inspection, timing, sample locking and external prediction. No cohort substitution or method change is proposed. Only after these conditions are resolved can the declared remaining readiness checks continue; external evaluation still needs separate authorization.
''')
text=f'''# Round 13 readiness

**NOT READY — stopped at the documentation/provenance gate, before external pixels.** No external evaluation was run. The eventual evaluation status is “external, single run”; current status is readiness preparation, blocked. Label-free inference with label-assisted development choices.

## Declarations

Both documents were written and hashed before the first external documentation read, at `{decl['timestamp_utc']}`:
- FROZEN_EXTERNAL.md SHA256 `{decl['files']['FROZEN_EXTERNAL.md']}`
- DECLARED_EXTERNAL.md SHA256 `{decl['files']['DECLARED_EXTERNAL.md']}`
- Declaration manifest SHA256 `{sha(OUT/'DECLARATION_MANIFEST.json')}`

The declarations contain all five CT and three MRI arms, fixed settings, all-axial primary slice policy, label-defined secondary range, absent-organ handling, empty-slice FP reporting, bootstrap95/10000/seed20261104, CT sample seed20261104 and the runtime-only n40/30/20 rule. No thresholds or prompts were changed after inspection. The freeze is a method contract; A1's all20 fitted assets are NOT yet materialized or hash-verified for external execution.

## Cohort roots and provenance

CT and MRI are mixed under the same root:
`{p['cohort_root_ct']}`

Public-label split directories are imagesTr/labelsTr and imagesVa/labelsVa. Test image contents were never opened. Source `{p['official_source_url']}`, DOI `{p['doi']}`. Local download request calls this v2; extracted dataset.json calls its internal release `{p['dataset_internal_release']}`. Both are recorded rather than silently treating them as identical version strings.

The prior download verification at `{p['archive']['prior_verification']['verified_utc']}` recorded:
- Archive size `{p['archive']['current_stat']['size_bytes']}` bytes (current stat matches official metadata).
- Official/prior verified MD5 `{p['archive']['prior_verification']['md5']}`.
- Prior archive SHA256 `{p['archive']['prior_verification']['sha256']}`.
- Metadata CSV recomputed MD5 `{p['metadata_csv_md5_recomputed']}` matches the downloaded official record.

No archive content was read or rehashed: it includes labels. These archive digests are historical evidence, not a fresh content-verification claim. No per-file extraction verification record was located. Exact extracted-image equality to that archive is UNVERIFIED. Source records support an official download, not a demonstrated preprocessed mirror; this does not prove the extracted files are unchanged. Full evidence and source-document hashes: COHORT_PROVENANCE.json.

## Path-only census

| Public split | Documented cases | Image/label paths both present | Online-only image files | Online-only label paths (stat only) |
|---|---:|---:|---:|---:|
| Training | 240 | 240 | 7 | 7 |
| Validation | 120 | 120 | 7 | 6 |

Producer: metadata_census.py; per-case output PUBLIC_CASE_PATH_CENSUS.json. These are mixed-modality **case counts**, not confirmed unique-patient counts or eligible sequence counts. The 240 test entries were excluded without opening their image/header/label contents. The online-only README was not opened. Online-only image paths are in ONLINE_ONLY_IMAGES.txt; label paths are in ONLINE_ONLY_LABEL_PATHS_STAT_ONLY.txt. Label downloads are not needed for readiness.

The official metadata CSV columns contain no sequence/weighting/phase/fat-suppression field. dataset.json has only a global CT modality value. Therefore T1 in-phase/T2 fat-suppressed eligibility and the >=10-patient rule cannot be established. CT case routing also remains unverified until authoritative case documentation is available. This does not assert that no eligible MRI exists.

Licence conflict: the local official Zenodo record states `{p['licences']['zenodo']}`; extracted dataset.json states `{p['licences']['dataset_json']}`. No legal conclusion was inferred and no network lookup occurred. Documented organ IDs are liver6/right kidney2/left kidney3/spleen1/background0; these were read from the documentation, not masks. Laterality/annotation completeness still need documentation confirmation.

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
'''
(OUT/'READINESS.md').write_text(text)
(OUT/'commands.txt').write_text('''Round 13 relevant commands (read-only inspection unless explicitly creating Round13 files)
Initial read-only workspace/development-document inspections are in the conversation tool record.
python3 audit/round13/declare.py
Directory/stat inventory of external_data and Dataset -> LOCAL_COHORT_PATH_INVENTORY.json
Read local AMOS README, DOWNLOAD_REQUEST.json, DOWNLOAD_VERIFIED.json, download_status.json, RESUME_20261031.md, zenodo_record_7262581.json; CSV header/first rows.
Read extracted dataset.json documentation (not image/label content).
rg --files audit external_data -g '*.json' -g '*.md' -g '*.py' -g '*.log' -g '*.txt' | rg -i '(amos|extract|handoff)' | head -65
python3 -u audit/round13/metadata_census.py
python3 audit/round13/finish_readiness.py
No external entry point, inference, training, download or scoring command was executed.
''')
manifest={'status':'NOT READY; documentation stop','timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'declaration_hashes_unchanged':decl['files'],'source_document_hashes':p['source_document_sha256'],'output_sha256':{str(x.relative_to(OUT)):sha(x) for x in sorted(OUT.rglob('*')) if x.is_file() and x.name not in ['MANIFEST.json','MANIFEST.sha256']},'self_hash_policy':'MANIFEST.sha256 hashes MANIFEST.json; neither self-referential file listed in output_sha256','earlier_artifacts_modified':False,'external_label_opens':0,'external_pixel_opens':0}
(OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');(OUT/'MANIFEST.sha256').write_text(sha(OUT/'MANIFEST.json')+'\n')
print('READINESS',OUT/'READINESS.md');print('MANIFEST',sha(OUT/'MANIFEST.json'));print('Declaration hashes unchanged. External pixels/labels opened: 0/0.')
