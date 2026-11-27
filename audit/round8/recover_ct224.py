from v3 import *
R=guard(labels=False);started=now();r7=ROOT/'audit/round7';rr=read(OUT/'CT/records.json');dest=OUT/'CT/224';idx=[i for i,r in enumerate(rr) if r['split']=='val'];index={a:dict(kind='packed',path=str(dest/(a+'.npy'))) for a in ['V3-base','V3-shift','K8-s0','K8-s1','K8-s2']};verified={}
for s in range(3):
 source=r7/f'CT_224/k8_s{s}/predictions.npy';assert sha(source)==read(r7/'FINAL_MANIFEST.json')['files'][str(source.relative_to(r7))];verified[str(source)]=sha(source)
 old=np.load(source);raw=np.load(dest/f'K8-s{s}.npy',mmap_mode='r');name=f'K8-s{s}-reference.npy';out=np.lib.format.open_memmap(dest/name,mode='w+',dtype=np.uint8,shape=raw.shape);out[:]=raw;out[idx,:,0]=old;out.flush();index[f'K8-s{s}']['path']=str(dest/name);assert np.array_equal(out[idx,:,0],old)
dump(dest/'index.json',index);dump(dest/'checks.json',dict(exact_prior_val_prediction_match=True,reference_policy='verified sealed Round7 val masks; fresh train predictions; failed-run arrays preserved',verified=verified,fit_patient_ids=read(r7/'CT_224/k8_s0/fit.json')['fit_patient_ids']))
dump(OUT/'ct224_recovery_ledger.json',dict(started=started,finished=now(),labels_read=False,reads=R,prior_process_ledger_unavailable=True,prior_guard='ct_stage_a.py guard(labels=False) was active; process stopped before ledger flush'))
