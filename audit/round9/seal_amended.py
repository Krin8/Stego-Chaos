from common import *
RUN=OUT/'amended';R=guard(False);m=read(OUT/'AMENDMENT_MANIFEST.json')
assert sha(OUT/'DECLARED_AMENDMENT.md')==m['amendment_sha256'];assert sha(OUT/'DECLARED.md')==m['declaration_sha256'];assert sha(OUT/'AMENDED_FOLDS.json')==m['folds_sha256']
ledger=read(RUN/'stageA_ledger.json');assert ledger['labels_read'] is False and not any(r['label'] for r in ledger['reads'])
checks=read(RUN/'stageA_checks.json');reused=checks['verified'];assert all(sha(n)==h for n,h in reused.items())
for n in ['src/modules.py','src/chaos_preprocessing.py','audit/final_pipeline_n3/segment_ct.py','audit/mri/common.py','audit/mri/round3/mask_rule.py']:reused[str(ROOT/n)]=sha(ROOT/n)
files={str(p.relative_to(OUT)):sha(p) for p in RUN.rglob('*') if p.is_file()}
for n in ['DECLARED.md','DECLARED_AMENDMENT.md','MANIFEST.json','AMENDMENT_MANIFEST.json','AMENDED_FOLDS.json','common.py','v31_amended.py','stage_a_amended.py','stage_b_amended.py','seal_amended.py','stage_a_amended.log']:files[n]=sha(OUT/n)
dump(OUT/'STAGE_A_SEAL_AMENDED.json',dict(timestamp=now(),files=files,reused=reused,label_files_opened=0,first_attempt_excluded=True,amendment_sha256=m['amendment_sha256']))
print('SEALED',sha(OUT/'STAGE_A_SEAL_AMENDED.json'),flush=True)
