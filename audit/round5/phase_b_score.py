from common import *
D=OUT/'phaseB';seal=read(D/'all_lopo_sealed.json');assert all(sha(D/p)==h for p,h in seal['manifests'].items());start=now();R=guard(labels=True)
rr=read(ROOT/'audit/naming/image_records.json');ys={224:np.load(ROOT/'audit/improve/scoring_masks_224.npy',mmap_mode='r'),512:np.load(ROOT/'audit/improve/scoring_masks_native.npy',mmap_mode='r')};rows=[]
for rel in seal['manifests']:
 folder=(D/rel).parent;mf=read(folder/'manifest.json');assert all(sha(folder/p)==h for p,h in mf['files'].items());fit=read(folder/'fit.json');packed=np.load(folder/'predictions.npy',mmap_mode='r');counts={(kind,res):np.zeros(3,np.int64) for kind in ['hard','F1'] for res in [224,512]}
 for j,i in enumerate(fit['test_indices']):
  for ki,kind in enumerate(['hard','F1']):
   native=np.unpackbits(packed[j,ki]).reshape(512,512).astype(bool)
   for res,p in [(512,native),(224,resize224(native).astype(bool))]:
    y=np.asarray(ys[res][i],bool);counts[kind,res]+=np.array([np.sum(p&y),np.sum(p&~y),np.sum(~p&y)],np.int64)
 for (kind,res),(tp,fp,fn) in counts.items():rows.append(dict(variant=fit['variant'],patient=fit['held_patient'],method=kind,resolution=res,abstained=fit['N3'] is None,tp=int(tp),fp=int(fp),fn=int(fn),iou=float(tp/max(1,tp+fp+fn)),dice=float(2*tp/max(1,2*tp+fp+fn))))
variants=read(D/'timing.json')['variants'];summ=[]
for variant in variants:
 for method in ['hard','F1']:
  for res in [224,512]:
   r=[x for x in rows if x['variant']==variant and x['method']==method and x['resolution']==res]
   for conditional in [False,True]:
    v=[x for x in r if not conditional or not x['abstained']];a=np.array([[x['iou'],x['dice']] for x in v]);summ.append(dict(variant=variant,method=method,resolution=res,conditional=conditional,n=len(v),abstention_fraction=sum(x['abstained'] for x in r)/len(r),iou_mean=float(a[:,0].mean()) if len(v) else None,iou_sd=float(a[:,0].std(ddof=1)) if len(v)>1 else None,dice_mean=float(a[:,1].mean()) if len(v) else None,dice_sd=float(a[:,1].std(ddof=1)) if len(v)>1 else None))
pids=sorted({x['patient'] for x in rows},key=int);matrix=np.array([[next(x['iou'] for x in rows if x['variant']==v and x['patient']==p and x['method']=='F1' and x['resolution']==224) for p in pids] for v in variants]);baseline=matrix[variants.index('B12')];rng=np.random.default_rng(20261012);boot=rng.integers(0,len(pids),size=(10000,len(pids)));contrasts=[]
for v,a in zip(variants,matrix):
 diff=(a-baseline)*100;b=diff[boot].mean(1);contrasts.append(dict(variant=v,mean_gain_points=float(diff.mean()),ci99=np.percentile(b,[.5,99.5]).tolist(),ci95=np.percentile(b,[2.5,97.5]).tolist(),patient_differences=diff.tolist()))
rank=sorted(range(len(variants)),key=lambda j:(-matrix[j].mean(),0 if variants[j]=='B12' else 1,int(variants[j][1:]) if variants[j]!='V12' else 99));winner=variants[rank[0]];contrast=next(c for c in contrasts if c['variant']==winner);accepted=contrast['mean_gain_points']>=3 and contrast['ci99'][0]>0
result=dict(highest_mean_variant=winner,accepted=accepted,selected=winner if accepted else 'B12',rule='highest mean gain >=3pp AND paired-bootstrap99% lower>0; otherwise keepB12 and stopB',patients=pids,bootstrap_seed=20261012,bootstrap_resamples=10000,contrasts=contrasts,summary=summ,rows=rows)
dump(D/'selection_results.json',result);dump(D/'selection_label_ledger.json',dict(start=start,stageA_manifest_sha256=sha(D/'all_lopo_sealed.json'),reads=R,patients=pids,mask_arrays='Both arrays include all2341 slices but scoring indexes only16 train patients. No labels used in preceding fits, N3, temperature or predictions.'));print('SELECTED',winner,'accepted',accepted,contrast,flush=True)
