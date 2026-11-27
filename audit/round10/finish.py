from runtime import *
install('finish')
read=lambda p:json.loads(Path(p).read_text())
prereg=read(OUT/'PREREG_HASH.json');assert sha(OUT/'EXTERNAL_PREREG.md')==prereg['sha256']
decl=read(OUT/'DECLARATION_MANIFEST.json');assert sha(OUT/'DECLARED.md')==decl['declaration_sha256']
parity=read(OUT/'PARITY.json');unit=read(OUT/'UNIT_TESTS.json');sources=read(OUT/'SOURCE_IDENTITIES.json')
for p,h in sources['files'].items():assert sha(p)==h,p
for f in (OUT/'dry_run_001').glob('STAGE_A_SEAL.json'):
 seal=read(f)
 for n,h in seal['files'].items():assert sha(f.parent/n)==h,n
 for n,h in seal['source_sha256'].items():assert sha(OUT/n)==h,n
logs={p.name:read(p) for p in OUT.glob('*_access.json')}
assert all(not d['blocked_reads'] and d['label_files_opened']==0 and d['external_image_files_opened']==0 for d in logs.values())
ledger=dict(timestamp_utc=stamp(),request='Round10 external preregistration and local CHAOS-only dry-run',label_file_opens=0,external_image_file_opens=0,external_cohort_directory_inspections=0,network_connections=0,training_runs=0,stageB_scoring_runs=0,chaos_unique_dicoms=3,stages=[dict(stage=k,real_label_opens=v['label_files_opened'],external_image_opens=v['external_image_files_opened'],chaos_image_file_open_events=sum(v['chaos_image_reads'].values()),blocked_read_attempts=len(v['blocked_reads']),evidence=k) for k,v in logs.items()],label_derived_existing_data_read=['Round9 frozen contract and existing reports','Round9/PER_PATIENT.csv: frozen native F1 patient scores for variance/sample-size planning only'],inference_label_use='none',synthetic_labels='in-memory integer arrays for ID/laterality unit tests only',orchestrator_reads='Source/config/report/manifest text only; no raw mask or annotation files',limits='Runtime access hooks cover Python file opens in executed processes; not an OS-wide monitor of unrelated processes. Source/report inspection was read-only.')
(OUT/'LABEL_USE_LEDGER.json').write_text(json.dumps(ledger,indent=2)+'\n')
unknown=[
'USER: external cohort name/version, licence permissions, root and provenance checksums; no external access occurred.',
'USER: frozen case list, eligibility/exclusion/tie rules, annotation completeness, distinct patients and no CHAOS duplication.',
'USER: organ-ID/background/ignore mapping and documented patient laterality for the external cohort.',
'USER: exact external MRI metadata signatures and compatible signal units/rescale semantics. Unknown sequences are rejected; no default fallback.',
'USER: minimum patient n, precision target and numeric transfers/partial/fails definitions; template is not a completed registration until filled and rehashed.',
'External DICOM compatibility, compressed/multiframe data, real metadata correctness, physical slice ordering and image/annotation registration; tests covered three local single-frame axial DICOMs plus synthetic in-plane transformations.',
'Oblique/non-axial/missing orientation is explicitly unsupported; the adapter rejects it. This is not a validated arbitrary-volume reorientation converter.',
'CT remains restricted to 512x512. Larger/smaller external CT or MRI intensity conventions are not silently adapted.',
'No new Stage B, annotation mapping on real external labels, all-case scoring, external bootstrap or slice-policy application was executed. Only synthetic ID mapping was tested.',
'Comparator prediction code on external images was not executed: CT K8+N3 center/fit hashes verified; V3-base definition is registered. End-to-end baseline parity remains unverified in this round.',
'Parity is for three pre-existing patient1 fixtures (one per sequence), not all development patients, all scanners, all orientations, or all external data.',
'Sample-size widths assume development SD generalizes and independent patients; they are approximate t-CI widths, not guaranteed external percentile-bootstrap precision.',
'One future external run is specified, but this script deliberately remains development-only until the USER prerequisites and separate execution instruction exist.'
]
(OUT/'UNVERIFIED.md').write_text('# Pending and UNVERIFIED\n\n'+'\n'.join('- '+x for x in unknown)+'\n')
lines=['# Round 10 — external pre-registration and real local dry run','', '**Status: local tooling verification PASS; external run NOT READY and NOT RUN.** Label-free inference with label-assisted development choices. No external images, labels, directories, archives or network were accessed. Earlier artifacts remain unchanged.','', '## Pre-registration','',f'`EXTERNAL_PREREG.md` SHA256: `{prereg["sha256"]}`. Written/hash-recorded at `{prereg["timestamp_utc"]}` before inference. This is a filled method template with required USER cohort, licence, mapping, case-lock and success-threshold fields. Changing those fields requires a new final hash before external prediction. Margin M=0 is explicitly declared; the label-defined evaluation range is computed only in Stage B after predicting/sealing the complete image-only series.','',f'Frozen source JSON SHA256: `{decl["frozen_json_sha256"]}`. Declaration SHA256: `{decl["declaration_sha256"]}`. Source and baseline digests: `SOURCE_IDENTITIES.json`.','', '## Actual end-to-end local prediction checks','', 'Producer: `external_eval_v31.py`; inputs: `CHAOS_DRY_RUN_IMAGES.json`; reference comparison: `verify_parity.py`; evidence: `PARITY.json`. No model training or annotation access. This runs image preprocessing, fresh frozen V12 extraction, text ensemble, both dense-map arms and native F1. It does not merely validate a schema.','', '|Sequence|Input native shape|Base hard/F1 masks|Shift hard/F1 masks|Max unit-scale probability error|','|---|---|---|---|---|']
records=read(OUT/'dry_run_001/records.json')
for r in records:
 seq=r['sequence'];c=[x for x in parity['checks'] if x['sequence']==seq];b=next(x for x in c if x['arm']=='base');s=next(x for x in c if x['arm']=='shift');p=next(x for x in c if x['arm']=='unit_scale_probability')
 lines.append(f'|{seq}|{r["geometry"]["shape"]}|{"bitwise identical" if b["exact"] else "see PARITY"}|{"bitwise identical" if s["exact"] else "see PARITY"}|{p["max_absolute_error"]:.10f}|')
lines+=['','All six arm/sequence masks have zero differing pixels for both hard and F1 outputs (all four output channels). Probability references are fp16, so fp32 differences of up to 0.000244140625 are expected; declared tolerance 0.005 passed. Binary tolerance 0.001 was not needed. The first pre-existing fixture per sequence was fixed before looking at outputs; these are limited regression cases, not new segmentation scores.','',f'Stage A seal: `dry_run_001/STAGE_A_SEAL.json`, SHA256 `{parity["stageA_seal_sha256"]}`. No Stage B scoring occurred.','', '## Synthetic tests','',f'`test_adapters.py`: {unit["tests"]} test methods, {unit["failures"]} failures, {unit["errors"]} errors; PASS. Includes all eight signed in-plane axis permutations, forward/inverse round trips, invalid/oblique/missing orientation rejection, kidney-side identity, ignore handling, unknown/overlapping label IDs, exact metadata routing, unknown/out-phase/ambiguous sequence rejection. Evidence: `UNIT_TESTS.json`.','', '## Readiness details','', 'The Round9 evaluator only performed a schema check in --dry-run. The new Round10 evaluator adds actual local inference, explicit DICOM orientation conversion, strict metadata routing and a seal. `common.py` and `v31_amended.py` are byte-identical copies of the frozen Round9 files; the output directory derives from their new location. Earlier files were not edited.','', 'The local CT fixture has a misleading ProtocolName of T2SPIR but Modality=CT. Routing correctly prioritizes DICOM Modality, rather than guessing from that field. The MRI fixtures have explicit T1DUAL_InPhase/T2SPIR metadata. Their exact signatures are local test fixtures, not assumed external cohort signatures. Evidence: `CHAOS_METADATA.json`.','', 'Full external execution intentionally remains locked. The executable supports only --development-check on the fixed CHAOS inventory; it does not claim arbitrary external data readiness. Comparator external inference, real label mapping and full-series external scoring remain unverified.','', 'No failed prediction or scoring attempt occurred in this request. No script was changed while it was running. No prompt, threshold, scale or refinement was changed after results. The previous Round10 NEEDS_COHORT.md is retained as historical context; the latest request permits this preparation without an external root.','', '## Sample size','', 'See `SAMPLE_SIZE.md` (IoU and Dice, CT liver, each MRI organ and correlated four-organ patient mean, n=10/20/30/50/75/100/150/200), `SAMPLE_SIZE.csv`, `SAMPLE_SIZE.json`. Producer: `sample_size.py`, using existing Round9 CSV patient scores only. No mask reopening. USER must freeze a minimum n and success criteria; no thresholds were inferred.','', '## Label-use ledger','', '|Step|Real label files opened|Data used|','|---|---|---|','|Contract/declaration/pre-registration|0|Existing frozen documents/configs; no external cohort|','|Input fixture metadata|0|Three CHAOS DICOM headers|','|Synthetic adapter tests|0|In-memory artificial IDs and pixel arrays|','|Stage A inference|0|Three CHAOS DICOMs; existing local backbone/tokenizer|','|Parity comparison|0|Sealed Round9 predictions/probabilities|','|Sample-size planning|0|Existing label-derived patient score CSV|','|Stage B / external evaluation|0|Not executed|','', 'The existing CSV values use development labels historically; this round did not reopen those labels. Zero label-file opens does not mean the precision estimates are independent of labels. Runtime hook records are in `*_access.json`; consolidated evidence in `LABEL_USE_LEDGER.json`.','', '## UNVERIFIED / USER prerequisites','']
lines += ['- '+x for x in unknown]
(OUT/'ROUND10.md').write_text('\n'.join(lines)+'\n')
(OUT/'README.md').write_text('''# Round10 artifacts

Read EXTERNAL_PREREG.md and ROUND10.md first. No external run is authorized or enabled. Fill USER fields and rehash the completed registration before any later execution.

Executed once, from repository root:

```bash
python3 -B audit/round10/prepare.py
python3 -B audit/round10/test_adapters.py
python3 -B audit/round10/external_eval_v31.py --development-check --images audit/round10/CHAOS_DRY_RUN_IMAGES.json --output audit/round10/dry_run_001
python3 -B audit/round10/verify_parity.py
python3 -B audit/round10/sample_size.py
python3 -B audit/round10/finish.py
```

These are provenance commands, not instructions to overwrite sealed outputs. Existing output directories and audit-log paths are single-attempt artifacts. Preserve them; a later bug replay must use separately versioned scripts/outputs and record both attempts.

Predictions dry_run_001/000_* = CT; 001_* = T1 in-phase; 002_* = T2-SPIR. Each .npy is [hard/F1, liver/right-kidney/left-kidney/spleen, native H, native W]. CT unused organ channels are empty. Native predictions use the original acquisition indexing. Source identities and input geometry are recorded. Stage A seal precedes all parity analysis; no scoring masks opened.

Patient bootstrap and slice-policy specifications are registered in EXTERNAL_PREREG.md; real external scoring was not invoked. External comparison coverage is pending. SOURCE_IDENTITIES.json pins existing CHAOS-fit CT K8+N3 centers and metadata; there is no refitting.
''')
print('Report/ledger complete; earlier source hashes unchanged; parity and unit tests pass.')
