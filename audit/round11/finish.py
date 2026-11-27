from runtime import *
install('report')
survey=json.loads((OUT/'HEADER_SURVEY.json').read_text());parity=json.loads((OUT/'PARITY.json').read_text());tests=json.loads((OUT/'GEOMETRY_TESTS.json').read_text());prereg=json.loads((OUT/'PREREG_HASH.json').read_text())
assert sha(ROOT/'audit/round10/EXTERNAL_PREREG.md')==prereg['previous_sha256']
oldmanifest=json.loads((ROOT/'audit/round10/FINAL_MANIFEST.json').read_text())
# Verify all prior Round10 artifacts covered by its existing manifest remain unchanged.
for rel,h in oldmanifest['files'].items():assert sha(ROOT/'audit/round10'/rel)==h,rel
for path,h in json.loads((OUT/'SOURCE_IDENTITIES.json').read_text())['files'].items():assert sha(path)==h,path
ledgers=[]
for p in sorted(OUT.glob('*_access.json')):
 d=json.loads(p.read_text());assert d['label_files_opened']==0 and d['external_image_files_opened']==0 and d['network_connections']==0 and not d['blocked_reads'],p
 ledgers.append(dict(stage=p.stem,labels=0,external_images=0,network=0,unique_approved_CHAOS_image_paths=len(d['chaos_image_reads']),ledger=p.name))
ledger=dict(timestamp_utc=stamp(),label_files_opened=0,external_images_opened=0,network_connections=0,stages=ledgers,report_stage='report_access.json is written on process exit; hash verifier checks it',scope='Header survey and feasibility read header tags only; conversion/inference read approved CHAOS image pixels. Parity reads predictions only. Tests use synthetic arrays, not real labels. No Stage B scoring ran.')
(OUT/'LABEL_USE_LEDGER.json').write_text(json.dumps(ledger,indent=2)+'\n')
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
text='''# Round 11 — external pre-run amendments

**Local tooling checks pass; external execution remains locked.** This is label-free inference with label-assisted development choices. The orientation tolerance is proposed from CHAOS metadata, not external performance. No labels, external data, training, installs or downloads were used. Earlier artifacts are unchanged.

## Header-only orientation survey

Producer: `survey_headers.py`; evidence: `HEADER_SURVEY.json`, `ANGLE_TABLE.csv`. Patient IDs are CHAOS directory IDs because anonymized DICOM PatientID can be empty; SOP and SeriesInstanceUID are retained. Increasing-column direction is IOP[0:3], increasing-row direction IOP[3:6], normal is their normalized cross product. Angles are degrees from the nearest cardinal axis: acos(max absolute normalized component). Table shows the maximum over every slice in a series; CSV/JSON also retain minima and UID-level provenance.

'''
summary=[]
for seq in ['CT','T1DUAL','T2SPIR']:
 rows=[r for r in survey['series_table'] if r['sequence']==seq]
 summary.append([seq,len(rows),sum(r['slices'] for r in rows),*[f"{max(r[a+'_max_deg'] for r in rows):.6f}" for a in ['column','row','normal']]])
text+=table(['Sequence','Series','DICOM slices','Column max °','Row max °','Normal max °'],summary)
text+='\n'+table(['Sequence','Patient','Slices','Column max °','Row max °','Normal max °'],[[r['sequence'],r['patient'],r['slices'],*[f"{r[a+'_max_deg']:.6f}" for a in ['column','row','normal']]] for r in survey['series_table']])
text+=f'''\nAll {survey['series']} series / {survey['files']} headers pass; no missing/invalid selected headers. Largest angle {survey['max_angle_deg']:.12f}°. Proposed tolerance **2.5°**, rounding upward to 0.1°. All 40 MRI and 20 CT series are admitted. `AMENDMENT_ORIENTATION.md` defines the acceptance and rejection rules. The most tilted header is also exercised by `test_geometry.py` (`GEOMETRY_TESTS.json`).

No resampling: signed permutations/flips retain actual residual obliquity; “left/posterior/superior” describes nearest directions. Native geometry is stored and inverted. DICOM physical ordering uses position projected onto normal. NIfTI is permuted in 3D, with RAS-to-LPS conversion, coded affine and mm validation; significant shear, conflicting qform/sform, invalid units and excessive tilt are rejected. Nonuniform slice spacing cannot be represented by a single affine and is rejected by the conversion check. This is not a demonstration of anatomical accuracy after oblique acquisition.

## NIfTI adapter and tests

New CLI: `external_eval_v31.py`; geometry: `geometry.py`. Frozen `common.py` and `v31_amended.py` are byte-identical to Round9 and checked against its hashes. The input manifest carries kind=dicom/nifti, file digest, sequence and documentary intensity/sequence provenance. CT NIfTI values already represent HU after NIfTI storage scaling; the original CT normalization is called with identity slope/intercept, never a second HU conversion. Original MRI normalizer functions are executed unchanged on canonical arrays. Save each native organ prediction as NIfTI with the original affine and index order, and as a multi-organ NPY stack. Output generation refuses existing directories. No label reader is called.

'''
text+=table(['Test','Producer/evidence','Result'],[
['48 permutations/flips, asymmetric coordinates, native mask round trips','test_geometry.py / GEOMETRY_TESTS.json','48/48 PASS'],
['Invalid geometry, units, sequence, HU evidence and conflicting affines','test_geometry.py / GEOMETRY_TESTS.json',f"{len(tests['negative_cases'])}/9 expected rejections"],
['NIfTI scaling exactly once','test_geometry.py / GEOMETRY_TESTS.json','PASS'],
['Real conversion: patient 1, 3 central adjacent slices per sequence','convert_chaos.py / CONVERSION_CHECKS.json','3 subvolumes; 9 image slices; exact central intensity parity'],
['CPU frozen base + shift inference','external_eval_v31.py / inference.log','9 NIfTI slices + 3 DICOM central-slice controls'],
['Native inverse and actual output NIfTI affine','verify_parity.py / PARITY.json','PASS; all saved organ masks match NPY'],
['Earlier Round10 manifest + frozen source identities','finish.py','Every recorded digest unchanged']])
text+='\n'+table(['Sequence','Arm','Preprocessed input','Base probability max abs error','Mask pixel differences'],[[r['sequence'],r['arm'],'bitwise identical',r['probability_max_abs_error'],r['differing_mask_pixels']] for r in parity['results']])
text+='''
The probability column measures the saved **base** probability array, shared as the base comparison for each sequence; shifted probabilities were not separately saved or numerically compared. Both base and shifted final masks were compared bitwise for hard/F1 and all four output organ channels (CT other-organ channels are empty by design). This distinguishes observed parity from unmeasured intermediate tensors. Tests cover middle slices of the three real subvolumes, not full-cohort prediction equivalence. No IoU/Dice or label-dependent statistics were computed.

## Metadata-only feasibility

`feasibility.py` reads only `pydicom.dcmread(stop_before_pixels=True,specific_tags=TAGS)` or a documentation CSV. `METADATA_TESTS.json` verifies the header-call contract and absence of pixel-array access. `FEASIBILITY.json` records **CT 20, T1DUAL 20, T2SPIR 20**, total 60 eligible series, zero rejected among the selected in-phase/T2/CT scope. Out-phase and annotation directories are excluded before reading. Counts are series eligibility by exact signatures/orientation, not cohort licence, annotation or patient completeness approval. Raw header PatientID can be empty, so patient-level counting is not claimed by the CLI; series UID distinguishes these anonymized series.

The rules file is `CHAOS_DRY_RUN_IMAGES.json` (copied unchanged from Round10). CT is Modality=CT; MR requires every saved exact SeriesDescription/ProtocolName/SequenceName/ImageType field to match uniquely; unknown/case-altered/out-phase signatures fail closed. All scanned CHAOS images match. `DOCUMENTATION_EXAMPLE.csv` is a synthetic example derived from these metadata signatures; its dry run accepts three documented sequences and excludes one unknown. Documentation-only counts explicitly do not verify geometry. External users must replace the example with prospectively documented exact signatures; no external directory was accessed.

## Pre-registration changes

`EXTERNAL_PREREG.md` and `PREREG_DIFF.patch` contain the complete updated template and unified diff. The existing zero margin is **M=0 mm**, measured along the acquisition normal; it preserves the prior zero-slice range. Any later positive margin must be declared before predictions. Label-defined first/last-organ range still belongs solely to a later sealed Stage B; this round did not compute it.

New USER fields cover NIfTI cohort sequence documentation/version, exact metadata/table key, phase/fat-suppression evidence, case-to-sequence table hash, affine units and intensity-scaling provenance. Unknown MRI sequence has no default fallback. Success categories and numeric thresholds remain USER placeholders unchanged. The historical frozen appendix is retained verbatim and explicitly identified as historical; the adapter amendment does not change its learned/fixed method parameters.

'''
text+=table(['Artifact','SHA-256'],[[n,sha(OUT/n)] for n in ['DECLARED.md','AMENDMENT_ORIENTATION.md','orientation_contract.json','EXTERNAL_PREREG.md','PREREG_DIFF.patch','dry_run_001/STAGE_A_SEAL.json']])
text+='''
`FINAL_MANIFEST.json` hashes all new files, including scripts, images, predictions, logs, synthetic fixtures and runtime support files. `FINAL_MANIFEST.sha256` provides the manifest's own hash (self-referential checksum files necessarily excluded). `seal_all.py` verifies every entry after writing. The declaration was hashed before the survey; the pre-registration/amendment was hashed before inference.

## Label-use ledger

'''+table(['Stage','Real label opens','External image opens','Access log'],[[r['stage'],0,0,r['ledger']] for r in ledgers])+'''
Report and final verification stages also read no labels; their access logs are included in the final manifest. The first census failed on an empty anonymized PatientID before writing a result. The correction and preserved first ledger are documented in IMPLEMENTATION_NOTES.md; no selection or parameter changed. There was no segmentation scoring stage.

## UNVERIFIED / limits

- External cohort, licence, case list, inclusion/exclusion completeness, exact sequence signatures, HU/signal provenance, annotation laterality and success thresholds remain USER/UNVERIFIED. The CLI deliberately rejects external execution until separately authorized and locked.
- No external compatibility or transfer performance is established. CHAOS-derived conversion is not an independent cohort.
- Actual label alignment/scoring after native inversion remains UNVERIFIED with real external annotations; synthetic indexing and output-affine preservation passed without labels.
- Real prediction parity covers three patient-1 central slices (plus inference on their neighbors), not all 60 series or real rotated/oblique volumes. Highest-angle acquisition was checked by headers only; all 48 stored orientations were checked synthetically.
- Enhanced/multiframe DICOM, sheared/nonuniform NIfTI geometry, 4D time/echo inputs, unknown spatial units and beyond-tolerance obliquity are unsupported, not silently repaired. Metadata tables cannot establish pixel integrity.
- Feasibility tool detects `.dcm` files in directory mode; differently named files require a documented inventory or extension before use. No hidden comprehensive-format claim.
- External Stage B range selection, metric computation and annotation-file mapping are not run here. Frozen comparators remain registered and unchanged; this round's executable check covers V3.1-base/shift only.
'''
(OUT/'ROUND11.md').write_text(text)
(OUT/'README.md').write_text('''# Round11 tooling

All commands are from the STEGO root; no installs or network are needed. Existing outputs are preserved; re-running needs fresh output/access-log names. Do not run external inference in this round.

Header survey: `PYTHONDONTWRITEBYTECODE=1 python3 audit/round11/survey_headers.py` (already completed; fixed result paths).

Metadata feasibility: `PYTHONDONTWRITEBYTECODE=1 python3 audit/round11/feasibility.py src/pytorch_data_dir/archive/CHAOS_Train_Sets/Train_Sets --rules audit/round11/CHAOS_DRY_RUN_IMAGES.json --output audit/round11/FEASIBILITY_NEW.json --audit-name feasibility_new`.

Inference already completed: `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 python3 audit/round11/external_eval_v31.py --images audit/round11/CHAOS_CONVERTED_IMAGES.json --output audit/round11/dry_run_001 --development-check`.

The NIfTI manifest route processes each canonical slice, applies frozen preprocessing and predictions, then restores every mask to native voxel indexing and affine. Source records, geometry and seals are saved with predictions. The only permitted fixture is local CHAOS; the external lock is intentional.

See ROUND11.md for outcomes and limits; EXTERNAL_PREREG.md for USER fields; PREREG_DIFF.patch for changes. Source-label files are blocked by runtime.py. No scoring labels are needed to verify geometry.
''')
print('Report written; prior manifested files unchanged; zero label opens')
