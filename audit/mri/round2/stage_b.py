from helpers import *
R=guard();seal=read(OUT/'stageA_manifest.json')
for name,h in seal['outputs'].items():assert sha(OUT/name)==h
for name,h in seal['scripts'].items():assert sha(OUT/name)==h
index={r['sample_id']:r['mask'] for r in read(BASE/'phase0_label_records.json')};results=[];clusters=[];names=[]
for seq in ('T1DUAL','T2SPIR'):
 rr=read(OUT/seq/'records.json');ys=[np.array(Image.open(index[r['sample_id']])) for r in rr]
 for k in (8,16,32):
  for seed in (0,1,2):
   folder=OUT/seq/f'transductive_k{k}_s{seed}';n=read(folder/'naming.json');m=read(folder/'multi_naming.json') if k!=8 else None
   names.append(dict(sequence=seq,k=k,seed=seed,N1=n['N1'],N2=n['N2'],N3=n['N3'],multi=m['subsets'] if m else None))
   if k in (16,32):
    raw=np.load(folder/'raw_clusters.npy',mmap_mode='r');conf=np.zeros((k,5),np.int64);tot=np.zeros(5,np.int64)
    for i,r in enumerate(rr):
     pred=p.inverse_grid(raw[i],r,'nearest',k).astype(int);y=np.zeros_like(ys[i],int)
     for j,code in enumerate(CODES,1):y[ys[i]==code]=j
     conf+=np.bincount((pred*5+y).ravel(),minlength=k*5).reshape(k,5);tot+=np.bincount(y.ravel(),minlength=5)
    for o in ORGANS:
     cols=[2,3] if o=='kidney' else [ORGANS.index(o)+1];tp=conf[:,cols].sum(1);fp=conf.sum(1)-tp;total=int(tot[cols].sum())
     for c in range(k):clusters.append(dict(sequence=seq,k=k,seed=seed,organ=o,cluster=c,**subset_stats(tp,fp,total,[c])))
   for arm in (['single'] if k==8 else ['single','multi']):
    for method in ('hard','soft_f1'):
     path=folder/f'{"multi_" if arm=="multi" else ""}{method}_packed.npy';packed=np.load(path,mmap_mode='r');acc={(o,scale):{} for o in ORGANS for scale in ('native','224')}
     for i,r in enumerate(rr):
      h,w=r['shape'];pred=np.unpackbits(packed[i],axis=1).reshape(4,320,320)[:,:h,:w];pred=np.concatenate([pred,(pred[1]|pred[2])[None]],0)
      for j,o in enumerate(ORGANS):
       yy=target(ys[i],o)
       for scale in ('native','224'):
        a,b=(pred[j],yy) if scale=='native' else (p.resize224(pred[j]),p.resize224(yy));v=acc[(o,scale)];v.setdefault(r['patient_id'],np.zeros(4,np.int64));v[r['patient_id']]+=counts(a,b)
     for (o,scale),v in acc.items():
      key='kidney' if 'kidney' in o else o;subset=m['subsets'][key] if arm=='multi' else [] if n['N3'][key] is None else [n['N3'][key]]
      results.append(dict(sequence=seq,k=k,seed=seed,arm=arm,method=method,scale=scale,organ=o,clusters=subset,cluster_count=len(subset),abstained=not subset,**finalize(v)))
   print('SCORED',seq,k,seed,flush=True)
dump(OUT/'scores.json',results);dump(OUT/'cluster_precision_recall.json',clusters);dump(OUT/'naming.json',names);dump(OUT/'stageB_ledger.json',dict(timestamp=stamp(),reads=sorted(R),label_use='scores and cluster precision/recall only after StageA seal verification'))
