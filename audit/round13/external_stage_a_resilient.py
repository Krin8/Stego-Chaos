"""Stage A execution safeguards; unchanged external_eval_v32.Runner.run_slice."""
from pathlib import Path
import json,time,os,zipfile,hashlib,datetime
from runtime import OUT,ROOT,sha,stamp,install

def write(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2)
def execute():
    auth=OUT/'EXTERNAL_RUN_AUTHORIZATION.json';a=json.loads(auth.read_text())
    assert a['explicit_user_approval'] and a['stage']=='A_ONLY_IMAGE_INFERENCE_AND_SEALING'
    assert not a['scoring_authorized'] and not a['label_open_decode_hash_authorized']
    for name,key in [('EXTERNAL_CASE_LOCK.json','case_lock_sha256'),('DECLARED_EXTERNAL.md','declaration_sha256'),('FROZEN_EXTERNAL.md','freeze_sha256')]:assert sha(OUT/name)==a[key]
    manifest=json.loads((OUT/'MANIFEST.json').read_text())
    assert sha(OUT/'MANIFEST.json')==a['readiness_manifest_sha256']
    for name in ['external_stage_a.py','external_eval_v32.py','archive_input.py','runtime.py','v31_amended.py','common.py','geometry.py','prototype_helpers.py','refinement_helpers.py']:
        assert sha(OUT/name)==manifest['files'][name],name
    output=OUT/'external_single_run';output.mkdir(exist_ok=True)
    if (output/'STAGE_A_SEAL.json').exists():raise RuntimeError('Global seal already exists; STOP without modifications')
    run_id=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    install('external_stage_a_'+run_id,[ROOT/'external_data/amos22/amos22.zip'])
    # ZIP member guard: only exact locked public IMAGE members may be opened.
    lock=json.loads((OUT/'EXTERNAL_CASE_LOCK.json').read_text())
    jobs=[(c,'CT') for c in lock['selected_ct_cases']]+[(r['case_id'],s) for r in lock['MRI_stress_records'] for s in ['T1DUAL','T2SPIR']]
    assert len(lock['selected_ct_cases'])==40 and len(lock['MRI_stress_records'])==58
    census=json.loads((OUT/'HEADER_CENSUS.json').read_text())
    allowed={r['source_zip_member'] for r in census['records'] if r['case_id'] in {c for c,s in jobs}}
    assert all('/images' in n and '/labels' not in n.lower() for n in allowed)
    original_open=zipfile.ZipFile.open;member_reads=[]
    def guarded_open(self,name,mode='r',pwd=None,*,force_zip64=False):
        if Path(self.filename).resolve()==(ROOT/'external_data/amos22/amos22.zip').resolve():
            member=name.filename if isinstance(name,zipfile.ZipInfo) else name
            if mode!='r' or member not in allowed:raise PermissionError('External member prohibited: '+member)
            member_reads.append(member)
        return original_open(self,name,mode,pwd,force_zip64=force_zip64)
    zipfile.ZipFile.open=guarded_open
    from external_eval_v32 import Runner
    from archive_input import load_public_image
    import numpy as np
    runner=Runner();records=[];excluded=[];accepted_files={};last_case=None
    for case,route in jobs:
        unit=output/case/route;unit.mkdir(parents=True,exist_ok=True)
        complete=unit/'COMPLETE.json'
        if complete.exists():
            entry=json.loads(complete.read_text())
            for rel,h in entry['files'].items():assert sha(output/rel)==h,rel
            accepted_files.update(entry['files']);accepted_files[str(complete.relative_to(output))]=sha(complete)
            records.append(entry['record']);print('REUSE_COMPLETED_UNIT',case,route,flush=True);continue
        for old in sorted(unit.glob('attempt_*')):
            if old.is_dir():excluded.append(str(old.relative_to(output)))
        attempt=unit/('attempt_'+run_id);attempt.mkdir(exist_ok=False)
        if case!=last_case:
            t=time.monotonic();values,geometry,receipt=load_public_image(case);decode_seconds=time.monotonic()-t;last_case=case
        start=time.monotonic();sums={};exclusive={};timing_rows=[]
        for index,image in enumerate(values):
            predictions,_,_,preprocessing,timing=runner.run_slice(image,route)
            expected={'A1','A2','A3','A4','A5'} if route=='CT' else {'B1','B2','B3'}
            assert set(predictions)==expected
            for arm,mask in predictions.items():
                assert mask.dtype in (np.dtype(bool),np.dtype(np.uint8)) and mask.shape[-2:]==image.shape
                assert np.all((mask==0)|(mask==1))
                np.savez_compressed(attempt/f'{index:04d}_{arm}.npz',bits=np.packbits(mask,axis=-1),shape=np.asarray(mask.shape))
                sums[arm]=sums.get(arm,0)+timing['amortized_arm_seconds'][arm]
                exclusive[arm]=exclusive.get(arm,0)+timing['exclusive_arm_seconds'][arm]
            write(attempt/f'{index:04d}_geometry.json',preprocessing)
            timing_rows.append(dict(index=index,**timing))
            if index%25==0:print('PROGRESS',case,route,index,len(values),stamp(),flush=True)
        record=dict(case_id=case,route=route,slices=len(values),seconds=time.monotonic()-start,image_decode_seconds=decode_seconds,amortized_arm_seconds=sums,exclusive_arm_seconds=exclusive,geometry=geometry,image_receipt=receipt,sequence_status='documented_CT' if route=='CT' else 'sequence_unknown_stress_test',actual_MRI_sequence=None,attempt=str(attempt.relative_to(output)),label_reads=0)
        write(attempt/'record.json',record);write(attempt/'timings.json',timing_rows)
        files={str(p.relative_to(output)):sha(p) for p in sorted(attempt.rglob('*')) if p.is_file()}
        write(complete,dict(timestamp=stamp(),files=files,record=record))
        accepted_files.update(files);accepted_files[str(complete.relative_to(output))]=sha(complete);records.append(record)
        print('UNIT_COMPLETE',case,route,len(values),len(records),len(jobs),stamp(),flush=True)
    # Include partial units from any earlier interruption explicitly as excluded.
    accepted_attempts={r['attempt'] for r in records}
    excluded=sorted({str(p.relative_to(output)) for p in output.glob('*/*/attempt_*') if str(p.relative_to(output)) not in accepted_attempts})
    write(output/'records.json',records)
    ledger=dict(stage='A_ONLY',external_label_opens=0,external_label_decodes=0,external_label_hashes=0,scoring_performed=False,reference_prediction_inspection=False,selection_between_arms=False,archive_member_reads=member_reads,archive_member_guard='exact locked public IMAGE members only',validation_label_reads=0,partial_attempts_excluded=excluded,stage_b_requires_separate_approval=True)
    write(output/'LABEL_USE_LEDGER.json',ledger)
    totals={}
    for r in records:
        for arm,seconds in r['amortized_arm_seconds'].items():
            key=r['route']+'/'+arm;totals[key]=totals.get(key,0)+seconds
    write(output/'RUNTIME_SUMMARY.json',dict(model_load_seconds=runner.load_seconds,amortized_arm_seconds=totals,definition='shared base forward divided across arms; shifted forward divided across shifted arms; excludes archive decode and output writes'))
    for name in ['records.json','LABEL_USE_LEDGER.json','RUNTIME_SUMMARY.json']:accepted_files[name]=sha(output/name)
    assert len(records)==156
    for rel,h in accepted_files.items():assert sha(output/rel)==h,rel
    source_names=['external_stage_a_resilient.py','external_stage_a.py','external_eval_v32.py','archive_input.py','runtime.py','v31_amended.py','common.py','geometry.py','prototype_helpers.py','refinement_helpers.py']
    seal=dict(timestamp=stamp(),declaration_sha256=a['declaration_sha256'],freeze_sha256=a['freeze_sha256'],case_lock_sha256=a['case_lock_sha256'],authorization_sha256=sha(auth),readiness_manifest_sha256=a['readiness_manifest_sha256'],label_opens=0,ct_cases=40,mri_volumes=58,completed_case_routes=156,excluded_partial_attempts=excluded,source_sha256={n:sha(OUT/n) for n in source_names},files=accepted_files,stage_b_authorized=False)
    write(output/'STAGE_A_SEAL.json',seal)
    (output/'STAGE_A_SEAL.sha256').write_text(sha(output/'STAGE_A_SEAL.json')+'\n')
    print('GLOBAL_STAGE_A_SEAL',sha(output/'STAGE_A_SEAL.json'),stamp(),flush=True)
    print('STOP_STAGE_B_NOT_AUTHORIZED',flush=True)
if __name__=='__main__':execute()
