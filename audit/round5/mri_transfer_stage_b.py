from common import *
import common
reuse(MRI/'common.py',['predict']);predict=common.predict
D=OUT/'phaseB';seal=read(D/'mri_all_sealed.json');assert all(sha(D/p)==h for p,h in seal['manifests'].items());R=guard(labels=True);start=now();labels={r['sample_id']:r for r in read(MRI/'phase0_label_records.json')};rows=[];oracle=[];organs=['liver','right_kidney','left_kidney','spleen'];codes=[63,126,189,252]
for rel in seal['manifests']:
 dest=(D/rel).parent;m=read(dest/'manifest.json');assert all(sha(dest/p)==h for p,h in m['files'].items());rr=read(dest/'records.json');seq=rr[0]['modality'];mode=dest.name
 for variant in ['B12',read(D/'confirmation_results.json')['selected']]:
  folder=dest/variant;fit=read(folder/'fit.json');grids=np.load(folder/'raw_clusters.npy',mmap_mode='r');conf={p:np.zeros((9,5),np.int64) for p in fit['fit_patients']}
  for i,r in enumerate(rr):
   y=np.array(Image.open(labels[r['sample_id']]['mask']));mapped=np.zeros_like(y,dtype=np.int64)
   for c,value in enumerate(codes,1):mapped[y==value]=c
   native=inverse_grid(grids[i],r,'nearest',8).astype(np.int64);conf[r['patient_id']]+=np.bincount((native*5+mapped).ravel(),minlength=45).reshape(9,5)
  # Label-assisted hard-assignment oracle: all8cluster subsets, scored only; never used by N1/N3.
  total=sum(conf.values())
  for oi,o in enumerate(organs):
   best=None
   for subset in range(256):
    ids=[j for j in range(8) if subset>>j&1];tp=int(total[ids,oi+1].sum());fp=int(total[ids].sum()-tp);fn=int(total[:,oi+1].sum()-tp);iou=tp/max(1,tp+fp+fn)
    if best is None or iou>best[0]:best=(iou,ids)
   for pid,c in conf.items():
    ids=best[1];tp=int(c[ids,oi+1].sum());fp=int(c[ids].sum()-tp);fn=int(c[:,oi+1].sum()-tp);oracle.append(dict(sequence=seq,mode=mode,variant=variant,organ=o,patient=pid,subset=ids,iou=tp/max(1,tp+fp+fn),dice=2*tp/max(1,2*tp+fp+fn),diagnostic='Native hard assignment, global cohort-label IoU-optimal subset; optimistic, no refinement; not inference result'))
  for rule in ['N1','N3']:
   for kind in ['hard','soft_f1']:
    packed=np.load(folder/(rule+'_'+kind+'.npy'),mmap_mode='r');counts={}
    for i,r in enumerate(rr):
     h,w=r['shape'];pr=np.unpackbits(packed[i],axis=1).reshape(4,320,320)[:,:h,:w].astype(bool);y=np.array(Image.open(labels[r['sample_id']]['mask']))
     for oi,(organ,code) in enumerate(zip(organs,codes)):
      for res in ['native','224']:
       pred=pr[oi] if res=='native' else resize224(pr[oi]).astype(bool);yy=(y==code) if res=='native' else resize224(y==code).astype(bool);key=(r['patient_id'],organ,res);counts.setdefault(key,np.zeros(3,np.int64));counts[key]+=np.array([np.sum(pred&yy),np.sum(pred&~yy),np.sum(~pred&yy)],np.int64)
    for (pid,organ,res),(tp,fp,fn) in counts.items():rows.append(dict(sequence=seq,mode=mode,variant=variant,rule=rule,method=kind,resolution=res,organ=organ,patient=pid,abstained=fit[rule]['kidney' if 'kidney' in organ else organ] is None,tp=int(tp),fp=int(fp),fn=int(fn),iou=float(tp/max(1,tp+fp+fn)),dice=float(2*tp/max(1,2*tp+fp+fn))))
keys=sorted({tuple(r[k] for k in ['sequence','mode','variant','rule','method','resolution','organ']) for r in rows});summ=[]
for key in keys:
 names=['sequence','mode','variant','rule','method','resolution','organ'];r=[x for x in rows if tuple(x[k] for k in names)==key]
 for cond in [False,True]:
  v=[x for x in r if not cond or not x['abstained']];a=np.array([[x['iou'],x['dice']] for x in v]);summ.append(dict(zip(names,key),conditional=cond,n=len(v),abstention_fraction=sum(x['abstained'] for x in r)/len(r),iou_mean=float(a[:,0].mean()) if len(v) else None,iou_sd=float(a[:,0].std(ddof=1)) if len(v)>1 else None,dice_mean=float(a[:,1].mean()) if len(v) else None,dice_sd=float(a[:,1].std(ddof=1)) if len(v)>1 else None))
contrasts=[];selected=read(D/'confirmation_results.json')['selected']
for seq,mode,_,rule,method,res,organ in [k for k in keys if k[2]=='B12']:
 a={r['patient']:r['iou'] for r in rows if (r['sequence'],r['mode'],r['variant'],r['rule'],r['method'],r['resolution'],r['organ'])==(seq,mode,'B12',rule,method,res,organ)};b={r['patient']:r['iou'] for r in rows if (r['sequence'],r['mode'],r['variant'],r['rule'],r['method'],r['resolution'],r['organ'])==(seq,mode,selected,rule,method,res,organ)};pids=sorted(a,key=int);delta=np.array([b[p]-a[p] for p in pids])*100;rng=np.random.default_rng(20261012);boot=delta[rng.integers(0,len(pids),size=(10000,len(pids)))].mean(1);contrasts.append(dict(sequence=seq,mode=mode,rule=rule,method=method,resolution=res,organ=organ,mean_gain_points=float(delta.mean()),ci99=np.percentile(boot,[.5,99.5]).tolist(),ci95=np.percentile(boot,[2.5,97.5]).tolist()))
dump(D/'mri_results.json',dict(rows=rows,summary=summ,paired_contrasts=contrasts,oracle=oracle));dump(D/'mri_label_ledger.json',dict(start=start,stageA_manifest_sha256=sha(D/'mri_all_sealed.json'),reads=R,usage='Scoring and separately labeled optimal-subset hard-assignment diagnostic only; all MRI predictions sealed before labels'))
