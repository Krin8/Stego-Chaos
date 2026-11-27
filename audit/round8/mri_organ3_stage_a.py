from v3 import *
R=guard(labels=False);started=now();model=Model();am=read(OUT/'AMENDMENT_MANIFEST.json');assert sha(OUT/'AMENDMENT_ORGAN_ONLY.md')==am['amendment_sha256'];assert sha(OUT/'ACTIVE_PARAMETERS.json')==am['active_parameters_sha256']
for seq in ['T1DUAL','T2SPIR']:
 dest=OUT/seq;rr=read(dest/'records.json');mode='original' if seq=='T1DUAL' else 'repaired';feat=np.load(ROOT/f'audit/round5/phaseB/mri/{seq}/{mode}/V12_features.npy',mmap_mode='r');arr=np.lib.format.open_memmap(dest/'organ3.npy',mode='w+',dtype=np.uint8,shape=(len(rr),2,4,12800));normalizer=normalize if seq=='T1DUAL' else normalize_repaired
 assert prompts(seq)[:3]==read(OUT/'ACTIVE_PARAMETERS.json')['organ_only_prompts'][seq]
 for start in range(0,len(rr),8):
  ids=list(range(start,min(start+8,len(rr))))
  with torch.inference_mode():p=(model.scale*(F.normalize(model.proj(torch.tensor(np.asarray(feat[ids],np.float32))),dim=-1)@model.text(seq)[:3].T)).softmax(-1).numpy().reshape(len(ids),28,28,3)
  for j,i in enumerate(ids):arr[i]=pack(predict(p[j],normalizer(rr[i]['dicom'])[0],rr[i],seq),320)
 arr.flush();index=read(dest/'index.json');index['organ-only']=dict(kind='packed',path=str(dest/'organ3.npy'));dump(dest/'index_final.json',index);print('ORGAN3_COMPLETE',seq,flush=True)
dump(OUT/'organ3_ledger.json',dict(started=started,finished=now(),labels_read=False,reads=R,amendment_sha256=sha(OUT/'AMENDMENT_ORGAN_ONLY.md')))
