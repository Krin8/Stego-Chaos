from helpers import *
R=guard();dump(OUT/'scoring_script_seal.json',dict(timestamp=stamp(),sha256=sha(OUT/'score.py'),labels_read=False));manifest=read(OUT/'stageA_manifest.json')
for field in ['scripts','outputs','dependencies']:
 for n,h in manifest[field].items():assert sha(Path(n) if field=='dependencies' else OUT/n)==h,n
dump(OUT/'stageB_started.json',dict(timestamp=stamp(),seal_sha256=sha(OUT/'stageA_manifest.json')))
parent=BASE/'round3/T2SPIR/repair_full_body';rr=read(parent/'data/records.json');index={r['sample_id']:r['mask'] for r in read(BASE/'phase0_label_records.json')};ys=[np.array(Image.open(index[r['sample_id']])) for r in rr];y224=[p.resize224(y) for y in ys];results=[];diagnostic=[]
for k in [8,16]:
 for seed in [0,1,2]:
  folder=OUT/f'k{k}_s{seed}';names=read(folder/'naming.json')['names'];paths=read(folder/'predictions.json');raw=np.load(parent/f'k{k}_s{seed}/raw_clusters.npy');conf=np.zeros((k,5),np.int64);total=np.zeros(5,np.int64)
  for i,r in enumerate(rr):
   pr=p.inverse_grid(raw[i],r,'nearest',k).astype(int);y=np.zeros_like(ys[i],int)
   for j,c in enumerate(CODES,1):y[ys[i]==c]=j
   conf+=np.bincount((pr*5+y).ravel(),minlength=(k+1)*5).reshape(k+1,5)[:k];total+=np.bincount(y.ravel(),minlength=5)
  for o,cols in [('liver',[1]),('spleen',[4]),('kidney',[2,3])]:
   tp=conf[:,cols].sum(1);allpix=conf.sum(1);precision=tp/np.maximum(1,allpix);iou=tp/np.maximum(1,total[cols].sum()+allpix-tp);eligible=np.flatnonzero(precision>.5);maj=max(eligible,key=lambda c:(tp[c],-c)) if len(eligible) else None;opt=int(iou.argmax())
   for rule,n in names.items():
    c=n[o];diagnostic.append(dict(k=k,seed=seed,organ=o,rule=rule,selected=c,majority=None if maj is None else int(maj),optimal=opt,majority_match=bool(c is not None and c==maj),optimal_match=bool(c is not None and c==opt)))
  for rule,n in names.items():
   for method in ['hard','soft_f1']:
    packed=np.load(paths[rule][method],mmap_mode='r');acc={(o,s):{} for o in ORGANS for s in ['native','224']}
    for i,r in enumerate(rr):
     h,w=r['shape'];pr=np.unpackbits(packed[i],axis=1).reshape(4,320,320)[:,:h,:w];pr=np.concatenate([pr,(pr[1]|pr[2])[None]],0)
     for j,o in enumerate(ORGANS):
      for scale in ['native','224']:
       a,b=(pr[j],target(ys[i],o)) if scale=='native' else (p.resize224(pr[j]),target(y224[i],o));d=acc[(o,scale)];d.setdefault(r['patient_id'],np.zeros(4,np.int64));d[r['patient_id']]+=counts(a,b)
    for (o,scale),v in acc.items():
     result=finalize(v);c=n['kidney' if 'kidney' in o else o];results.append(dict(k=k,seed=seed,rule=rule,method=method,scale=scale,organ=o,selected=c,abstained=c is None,nonzero_patient_fraction=float(np.mean([r['iou']>0 for r in result['patients']])),**result))
  print('SCORED',k,seed,flush=True)
dump(OUT/'scores.json',results);dump(OUT/'naming_diagnostics.json',diagnostic);dump(OUT/'stageB_ledger.json',dict(timestamp=stamp(),reads=sorted(R),labels_use='Scoring and oracle-choice diagnosis only'))
