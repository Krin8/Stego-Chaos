"""Assemble readiness evidence. No real image or label content is opened here."""
from pathlib import Path
import json,hashlib,datetime,collections,csv
O=Path(__file__).resolve().parent;R=O.parents[1]
def read(n):return json.loads((O/n).read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
amend=read('DECLARATION_AMENDED_MANIFEST.json')
for n,h in amend['files'].items():assert sha(O/n)==h,n
for seq in ['CT','T1DUAL','T2SPIR']:
    d=O/'timing'/seq;s=json.loads((d/'STAGE_A_SEAL.json').read_text())
    for n,h in s['files'].items():assert sha(d/n)==h,(seq,n)
assert read('GEOMETRY_TESTS.json')['passed'] and read('LABEL_MAPPING_TESTS.json')['passed']
assert read('CONVERSION_REGRESSION.json')['passed']
reg=read('SAVED_REGRESSION.json');assert reg['complete'] and reg['all_compared_masks_bitwise_equal']
checks=read('AMOS_CHECKSUMS.json');assert all(r['matches'] for r in checks['files'])
lock=read('EXTERNAL_CASE_LOCK.json');census=read('HEADER_CENSUS.json');ct=read('CT_INTENSITY_CHECKS.json');mri=read('MRI_ORIENTATION.json');fit=json.loads((O/'chaos_all20/prototype_fit.json').read_text())
ledger={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'real_label_file_opens':0,'real_label_members_decoded':0,'real_label_file_hashes':0,'CHAOS_ground_truth_opens':0,'external_models_run':0,'external_scores_produced':0,'archive_exception':{'opaque_archive_bytes_hashed':checks['files'][1]['bytes'],'contains_compressed_label_bytes':True,'label_members_decompressed_or_interpreted':False,'authorization':'User explicitly required current archive MD5 verification'},'external_image_headers_read':census['summary']['header_reads'],'external_image_members_decoded_for_authorized_readiness_only':{'CT_intensity_all_locked_cases':len(ct['cases']),'MRI_image_only_orientation':len(mri['image_receipts'])},'external_pixel_read_receipts':['CT_INTENSITY_CHECKS.json','MRI_ORIENTATION.json'],'external_header_read_receipts':'HEADER_READ_LEDGER.json','documentation_reads':['AMOS_README_LOCAL_COPY.md','COHORT_PROVENANCE.json','LICENCE.txt'],'approved_hydration':{'external_document_readme':True,'CHAOS_CT_image_files':219,'external_cohort_image_downloads':0,'label_downloads':0},'CHAOS_prediction_checks':'timing/*/STAGE_A_SEAL.json; CONVERSION_REGRESSION.json; SAVED_REGRESSION.json','note':'Low-level access logs count direct file opens. Archive image-member pixel decodes are counted separately above. Synthetic label mapping tests use generated integers only.'}
(O/'LABEL_USE_LEDGER.json').write_text(json.dumps(ledger,indent=2)+'\n')
rows=[]
for seq in ['CT','T1DUAL','T2SPIR']:
    t=read('timing/'+seq+'/TIMING.json')
    for p in t['patients']:
        row={'sequence':seq,'patient':p['patient'],'slices':p['slices'],'all_arms_elapsed_seconds':p['elapsed_seconds'],'model_load_seconds_once':t['model_load_seconds']}
        for arm,v in p['amortized_arm_seconds'].items():row[arm]=v
        rows.append(row)
fields=['sequence','patient','slices','all_arms_elapsed_seconds','model_load_seconds_once','A1','A2','A3','A4','A5','B1','B2','B3']
with (O/'TIMING_TABLE.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
ct_lines=['| Patient | Slices | A1 s | A2 s | A3 s | A4 s | A5 s | All arms elapsed s |','|---|---:|---:|---:|---:|---:|---:|---:|']
mr_lines=['| Sequence | Patient | Slices | B1 s | B2 s | B3 s | All arms elapsed s |','|---|---|---:|---:|---:|---:|---:|']
for r in rows:
    if r['sequence']=='CT':ct_lines.append('| '+str(r['patient'])+' | '+str(r['slices'])+' | '+' | '.join(f"{r[a]:.2f}" for a in ['A1','A2','A3','A4','A5','all_arms_elapsed_seconds'])+' |')
    else:mr_lines.append('| '+r['sequence']+' | '+str(r['patient'])+' | '+str(r['slices'])+' | '+' | '.join(f"{r[a]:.2f}" for a in ['B1','B2','B3','all_arms_elapsed_seconds'])+' |')
counts=collections.Counter((r['slope'],r['intercept']) for r in ct['cases'])
ex=read('MRI_EXCLUDED.json');rejected=read('CONVERSION_REGRESSION.json')['rejected_nonuniform_fixtures']
report=f'''# Round13 external readiness

**READY for the declared single-run CT evaluation and sequence-unknown MRI stress test, pending explicit user authorization.** External predictions and scores have not been produced. Label-free inference with label-assisted development choices. All CHAOS patients informed earlier choices.

## Cohort and fixed case lock

- Official AMOS archive DOI10.5281/zenodo.7262581, https://zenodo.org/records/7262581. The local download request records v2. The archived dataset.json records internal release1.0,01/05/2022. These release strings are preserved explicitly.
- Mixed-modality local root `{R/'external_data/amos22/extracted/amos22'}`. Public imagesTr/labelsTr and imagesVa/labelsVa only. The validated local archive supplies image bytes directly where necessary. Test cases remain excluded.
- README case rule is ID<500 for CT and ID>=500 for MRI. It gives no per-case sequence, phase or plane. README was made local and matched byte-for-byte to the copy inside the verified official archive.
- CT has300 publicly paired cases.208 meet the inherited native512x512 contract.92 larger-frame cases are excluded without resampling. The frozen random ordering uses NumPy default_rng(seed20261104) over sorted eligible IDs.
- CT sample is40 cases,6476 slices. The measured conservative five-arm projection is{lock['estimates'][0]['seconds']/3600:.3f}hours, below24hours. Candidate n30 projects{lock['estimates'][1]['seconds']/3600:.3f}hours and n20 projects{lock['estimates'][2]['seconds']/3600:.3f}hours. Selection used CHAOS timing and external header slice counts only. Case IDs and all header metadata are fixed in EXTERNAL_CASE_LOCK.json.
- MRI has60 publicly paired volumes.58 satisfy the stored-plane/geometry check. Excluded IDs are{', '.join(r['case_id'] for r in ex)}. Exact angles/reasons appear in MRI_EXCLUDED.json. Every included volume receives BOTH frozen T1 and T2 routes, each with B1,B2,B3. This is explicitly a sequence-mismatch stress test. No per-volume route selection or choice between arms is allowed. True sequence-specific primary MRI evaluation remains unavailable.
- Case IDs are the reporting units. Unique-patient independence cannot be independently established from the supplied metadata and remains UNVERIFIED. Counts above describe volumes/cases.

Producers are header_census.py and select_ct_runtime.py. The source-header ledger contains360 reads and zero pixel-array accesses. The case lock precedes CT pixel-statistic inspection.

## Integrity and licence

| File | Current MD5 | Official comparison | Result |
|---|---|---|---|
| labeled_data_meta_0000_0599.csv | {checks['files'][0]['md5']} | 524fdc33d32ca06b37ae4b5ff4ddf5f4 | MATCH |
| amos22.zip | {checks['files'][1]['md5']} | 67717b2a483ac0744c89c3016b7aaef7 | MATCH |

Archive SHA256 is `{checks['files'][1]['sha256']}`. Current checksums were produced by verify_amos.py and recorded in AMOS_CHECKSUMS.json. The whole archive was hashed as authorized opaque bytes, including compressed label bytes. No label member was decompressed or interpreted. Each subsequently inspected image member passed ZIP CRC and the frozen header hash and has its own SHA256 receipt. Exact equality of every extracted filesystem copy remains unnecessary for this archive-backed loader and UNVERIFIED for copies not inspected.

LICENCE.txt preserves the three user-supplied statements verbatim, Zenodo CC BY4.0, dataset.json CC BY-SA4.0, AMOS paper CC BY-NC-SA. The working restriction is attribution, non-commercial, share-alike. No redistribution of data or derived masks is planned. The paper licence text has not been independently verified here. This working assumption does not resolve the differing licence records.

## Frozen arms

| Arm | Method | Route/settings |
|---|---|---|
| A1 | All20 CHAOS B12 K8 teacher + medoid prototypes | teacher0.30, readout0.20 |
| A2 | V3.2 V12 dense base | CT scale1, threshold0.40 |
| A3 | V3.1 ensemble shifted map | CT scale1, threshold0.40 |
| A4 | All20 CHAOS B12 K8+N3 F1 | threshold0.30 |
| A5 | V3.1 ensemble shifted calibration check | CT scale1, threshold0.30 |
| B1-T1 / B2-T1 | dense base / shifts | T1 template/preprocessing,scale0.5,threshold0.30 |
| B1-T2 / B2-T2 | dense base / shifts | T2 template/preprocessing,scale0.5,threshold0.40 |
| B3-T1 / B3-T2 | V3.1 default dense base | respective template/preprocessing,scale1,threshold0.50 |

All MRI routes run on all58 included scans. Every CT arm runs on the same40 locked cases. Frozen prompts,448input,28x28base grid,shift offsets,F1 morphology and mean/std are in FROZEN_EXTERNAL.md. No method was selected from AMOS pixels. The all20 A1/A4 assets were built from2341 CHAOS slices with the exact Round12 K8 fit/naming and medoid procedure. N1=N2=N3=C{fit['N3']}. Prototype temperature is{fit['temperature']:.12g}. Asset seal `{sha(O/'chaos_all20/ASSET_SEAL.json')}`. Producer build_chaos_assets.py, using copied prototype_helpers.py and refinement_helpers.py. Neural-network weights remained frozen, and no gradient training ran.

## CHAOS timing through the shared prediction entry

CT patients1,2,5 are the three lowest available IDs. Patient3 in the initial literal plan did not exist. This metadata-only fixture correction was declared and rehashed before inference. MRI uses patients1,2,3 per sequence. CPU torch threads2. Timings include preprocessing, all forward passes and prediction writing. Per-arm seconds below allocate shared base-forward time across arms and shared shift time across shifted arms. They are amortized contributions, not separate standalone process timings. Model load is recorded separately in TIMING_TABLE.csv. The external estimate includes one model load. Archive decoding, later statistical scoring and machine variability remain outside this estimate.

'''+ '\n'.join(ct_lines)+'\n\n'+'\n'.join(mr_lines)+f'''

Producer external_eval_v32.py, outputs timing/<sequence>/TIMING.json and STAGE_A_SEAL.json. The same Runner.run_slice is used by the prepared external driver.

## Converter and regression gates

| Check | Outcome |
|---|---|
|48 signed axis permutations | PASS, exact native inverse |
|9 invalid geometry/unit/scaling cases | PASS, fail closed |
|AMOS label-ID mapping on synthetic volume | PASS,48 orientations and3 rejection cases |
|CHAOS DICOM to NIfTI conversion | PASS on9 patient/sequence fixtures,33 arm comparisons, zero pixel differences |
|Saved Round12 prediction regression | PASS,24 fixed-slice arm comparisons, zero pixel differences |
|All20 CHAOS fit and naming | Sealed, C6 accepted by N1/N2/N3 |
|External stage execution | Prepared, requires later explicit approval receipt |

GEOMETRY_TESTS.json, LABEL_MAPPING_TESTS.json, CONVERSION_REGRESSION.json and SAVED_REGRESSION.json contain producing scripts and input/output hashes. Conversion first encountered unequal CT patient5 slice spacing and rejected a single affine for that three-slice stack. The failed attempt is preserved in conversion_attempt1/. The corrected fixture retained that rejection and checked the exact central single slice, with no interpolation. CONVERSION_BUG_RECORD.json documents this pre-external implementation correction. Actual per-slice DICOM timing continued to use every original slice.

## Image-only checks

CT_INTENSITY_CHECKS.json contains all40 locked-volume statistics and input receipts. Stored slope is1 for every checked CT.20 volumes use intercept−1024 and20 use intercept0. NIfTI scaling is applied exactly once before the unchanged[-150,250]window. Every checked volume has air-range support, with fractions between{min(r['fraction_air_minus1100_to_minus700'] for r in ct['cases']):.4f} and{max(r['fraction_air_minus1100_to_minus700'] for r in ct['cases']):.4f} in[-1100,−700]. These statistics support HU plausibility. Physical HU calibration cannot be proven from image values alone.

CT_ORIENTATION.png shows the first3 fixed random CT cases. MRI_ORIENTATION.png shows the smallest3 eligible MRI IDs. I inspected both images. Their anterior/posterior display and posterior spine placement are consistent with the affine-derived orientation. Anatomical appearance did not change any frame or route. Left/right names are supplied by header geometry, without label corroboration. MRI sequence was not inferred. Display percentile scaling in the MRI montage is for visualization only.

MRI_EXCLUDED.json records the two exclusions under the inherited2.5degree limit. Affines identify the stored slice plane. Original acquisition plane after any upstream resampling remains UNVERIFIED.

## Evaluation contract and authorization gate

Primary uses all axial slices. Secondary uses the StageB label-defined first-to-last target-organ-bearing range with0mm margin. Patient-pooled IoU/Dice, patient mean/sample SD/min/max, patient bootstrap95% with10000 resamples and seed20261104. Paired CIs are A1−A5,A2−A5,B1−B3 for each MRI route. Report every arm, empty-GT FP pixels and slice counts, absent organs and abstentions. No CT/MRI or route pooling and no pass/fail thresholds. Missing annotation is not background. Detailed denominator and empty-mask rules are in FROZEN_EXTERNAL.md.

The prepared command, to run only after user approval and creation of its hash-bound authorization receipt, is

```bash
python3 audit/round13/external_stage_a.py --authorization audit/round13/EXTERNAL_RUN_AUTHORIZATION.json
```

No authorization receipt was created. The driver uses the tested shared inference entry, accepts only the fixed public-label case list, seals all image-only predictions, and ends before scoring. Whole-cohort external orchestration is unexecuted. The later StageB scorer must verify that global seal before opening masks. It is not run in this readiness task.

## Label-use ledger

- External label files opened or independently hashed,0.
- External label members decoded/interpreted,0.
- CHAOS ground-truth mask files opened,0.
- External image headers read,360.
- External image members decoded for the authorized CT intensity check,40.
- External image members decoded for the authorized MRI orientation montage,3.
- External model predictions/scores,0.
- Archive bytes hashed,{checks['files'][1]['bytes']}, including compressed label members as specifically authorized opaque content.
- Authorized hydration completed for the README and219 CHAOS CT image files. No external image or label download was performed.

LABEL_USE_LEDGER.json distinguishes direct file opens, archive hashing and decoded image members. Synthetic test volumes contain generated integers only. Earlier project source and result contents were left unchanged. Availability flags changed only through authorized hydration.

## UNVERIFIED and limits

- MRI sequence and true sequence-specific transfer. The declared result is a mismatch stress test over both frozen routes.
- Original acquisition plane where upstream resampling could have changed stored axes.
- Independent patient identities beyond AMOS case IDs. Bootstrap interpretation assumes one independent case per patient.
- Exact physical HU calibration from external documentation. The image-only range/scaling checks passed plausibility assessment.
- Paper licence wording and the legal reconciliation of licence statements, subject to the user's restrictive working assumption.
- External accuracy, full external orchestration, scoring, and actual full-run runtime. The estimate is based on measured CHAOS inference.
- The native512 contract excludes92 of300 labeled CT volumes. Conclusions apply to the locked eligible subset.

**Readiness decision: ready for the frozen40-case CT run and58-case MRI stress test under the disclosed assumptions, awaiting user permission.** Full manifest identity is recorded in MANIFEST.sha256. No external performance claim is available.
'''
(O/'READINESS.md').write_text(report)
(O/'NEEDS_DOCUMENTATION.md').write_text('''# Earlier documentation stop superseded
The user authorized the restrictive licence working assumption and sequence-unknown MRI stress test. The README was hydrated and matched to the official archive. See READINESS.md and DECLARED_EXTERNAL.md for the amended scope. Remaining documentation limits are explicitly UNVERIFIED in READINESS.md. No further download or external evaluation authorization is inferred.
''')
with (O/'commands.txt').open('a') as f:
    f.write('\nResumed readiness commands\npython3 audit/round13/amend_20261104.py\npython3 -u audit/round13/verify_amos.py\npython3 -u audit/round13/header_census.py\npython3 audit/round13/test_geometry.py\npython3 audit/round13/test_label_mapping.py\npython3 -u audit/round13/build_chaos_assets.py\npython3 -u audit/round13/external_eval_v32.py --development-check --sequence T1DUAL\npython3 -u audit/round13/external_eval_v32.py --development-check --sequence T2SPIR\npython3 -u audit/round13/hydrate_chaos.py\npython3 -u audit/round13/external_eval_v32.py --development-check --sequence CT\npython3 audit/round13/select_ct_runtime.py\npython3 -u audit/round13/mri_orientation_montage.py\npython3 -u audit/round13/ct_intensity_and_orientation.py\npython3 -u audit/round13/conversion_regression.py (initial failed irregular-spacing fixture preserved, corrected rerun passed)\npython3 audit/round13/regression_saved.py\npython3 audit/round13/finalize_round13.py\n')
manifest={'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'READY_WITH_DISCLOSED_ASSUMPTIONS_AWAITING_EXPLICIT_EXTERNAL_RUN_APPROVAL','external_evaluation_started':False,'declaration_sha256':sha(O/'DECLARED_EXTERNAL.md'),'freeze_sha256':sha(O/'FROZEN_EXTERNAL.md'),'amendment_manifest_sha256':sha(O/'DECLARATION_AMENDED_MANIFEST.json'),'case_lock_sha256':sha(O/'EXTERNAL_CASE_LOCK.json'),'label_ledger_sha256':sha(O/'LABEL_USE_LEDGER.json'),'files':{str(p.relative_to(O)):sha(p) for p in sorted(O.rglob('*')) if p.is_file() and p not in [O/'MANIFEST.json',O/'MANIFEST.sha256']},'self_hash_policy':'MANIFEST.sha256 hashes MANIFEST.json, both excluded from their own file list'}
(O/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');(O/'MANIFEST.sha256').write_text(sha(O/'MANIFEST.json')+'\n')
print(json.dumps({'status':manifest['status'],'CT':lock['selected_n'],'MRI':len(lock['MRI_stress_records']),'manifest_sha256':sha(O/'MANIFEST.json'),'files':len(manifest['files'])},indent=2))
