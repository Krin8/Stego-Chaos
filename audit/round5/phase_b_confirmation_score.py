from common import *
D=OUT/'phaseB';selection=read(D/'selection_results.json');assert selection['accepted'];seal=read(D/'confirmation_sealed.json');assert all(sha(D/p)==h for p,h in seal['manifests'].items());start=now();R=guard(labels=True)
rr=read(ROOT/'audit/naming/image_records.json');ys={224:np.load(ROOT/'audit/improve/scoring_masks_224.npy',mmap_mode='r'),512:np.load(ROOT/'audit/improve/scoring_masks_native.npy',mmap_mode='r')};rows=[]
for rel in seal['manifests']:
 folder=(D/rel).parent;m=read(folder/'manifest.json');assert all(sha(folder/p)==h for p,h in m['files'].items());fit=read(folder/'fit.json');packed=np.load(folder/'predictions.npy',mmap_mode='r');counts={}
 for j,i in enumerate(fit['test_indices']):
  pid=str(rr[i]['patient'])
  for ki,kind in enumerate(['hard','F1']):
   native=np.unpackbits(packed[j,ki]).reshape(512,512).astype(bool)
   for res,p in [(512,native),(224,resize224(native).astype(bool))]:
    y=np.asarray(ys[res][i],bool);key=(pid,kind,res);counts.setdefault(key,np.zeros(3,np.int64));counts[key]+=np.array([np.sum(p&y),np.sum(p&~y),np.sum(~p&y)],np.int64)
 for (pid,kind,res),(tp,fp,fn) in counts.items():rows.append(dict(variant=fit['variant'],patient=pid,method=kind,resolution=res,abstained=fit['N3'] is None,tp=int(tp),fp=int(fp),fn=int(fn),iou=float(tp/max(1,tp+fp+fn)),dice=float(2*tp/max(1,2*tp+fp+fn))))
pids=['5','6','8','30'];variants=['B12',selection['selected']];matrix=np.array([[next(x['iou'] for x in rows if x['variant']==v and x['patient']==p and x['method']=='F1' and x['resolution']==224) for p in pids] for v in variants]);diff=100*(matrix[1]-matrix[0]);rng=np.random.default_rng(20261012);b=diff[rng.integers(0,4,size=(10000,4))].mean(1);passed=diff.mean()>=0 and np.sum(diff < -3)<=1
result=dict(selected=selection['selected'],passed=bool(passed),mean_gain_points=float(diff.mean()),drops_over3=int(np.sum(diff < -3)),patient_differences=diff.tolist(),ci99=np.percentile(b,[.5,99.5]).tolist(),ci95=np.percentile(b,[2.5,97.5]).tolist(),patients=pids,rows=rows)
dump(D/'confirmation_results.json',result);dump(D/'confirmation_label_ledger.json',dict(start=start,stageA_manifest_sha256=sha(D/'confirmation_sealed.json'),patients=pids,reads=R));print(json.dumps(result,indent=2))
