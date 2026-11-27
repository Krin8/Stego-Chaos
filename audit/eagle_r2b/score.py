from pathlib import Path
import json,hashlib,time,sys
import numpy as np
from scipy import ndimage as nd
p=Path(__file__).resolve().parent;root=p.parents[1]
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(q):return json.loads(q.read_text())
def put(name,obj):(p/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
split=sys.argv[1];assert split in ('train','val')
if split=='val':assert load(p/'freeze.json')['passes']
assert load(p/'panel_decision.json')['passed']
seal=load(p/(split+'_seal.json'));assert seal['labels']==0
recordpath=root/'audit/naming/image_records.json';records=load(recordpath);ids=[i for i,r in enumerate(records) if r['split']==split];assert set(map(int,seal['predictions']))==set(ids)
folder=p/(split+'_predictions')
for i in ids:assert sha(folder/f'{i:04d}.npz')==seal['predictions'][str(i)]
source=root/'audit/improve/scoring_masks_224.npy';ledger=p/(split+'_label_reads.jsonl')
rows={};diff={}
with ledger.open('x') as log, source.open('rb',buffering=0) as f:
    assert np.lib.format.read_magic(f)==(1,0);shape,order,dtype=np.lib.format.read_array_header_1_0(f)
    assert shape==(len(records),224,224) and not order and dtype==np.uint8
    offset=f.tell();f.seek(0);log.write(json.dumps({'path':str(source),'header_sha256':hashlib.sha256(f.read(offset)).hexdigest(),'header_bytes':offset})+'\n');log.flush()
    for i in ids:
        assert records[i]['split']==split
        pos=offset+i*224**2;f.seek(pos);raw=f.read(224**2);assert len(raw)==224**2
        log.write(json.dumps(dict(index=i,patient=records[i]['patient'],offset=pos,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))+'\n');log.flush()
        y=np.frombuffer(raw,np.uint8).reshape(224,224).astype(bool);edge=y&~nd.binary_erosion(y,structure=np.ones((3,3)))
        band=nd.distance_transform_edt(~edge)<=8 if edge.any() else np.zeros_like(y)
        with np.load(folder/f'{i:04d}.npz') as a:
            for k in a.files:
                mask=np.unpackbits(a[k]).reshape(224,224).astype(bool)
                tp=int((mask&y).sum());fp=mask&~y;fn=~mask&y;nf=int(fp.sum());nn=int(fn.sum())
                rows.setdefault(k,[]).append([tp,nf,nn,int((fp&band).sum()),int((fn&band).sum()),tp/max(1,tp+nf+nn),2*tp/max(1,2*tp+nf+nn)])
                if split=='train' and k.startswith(('W2','W3')):
                    base='W1_'+k.split('_')[1];diff[k]=diff.get(k,0)+int(np.unpackbits(a[k]^a[base]).sum())
pts=np.array([records[i]['patient'] for i in ids]);unique=sorted(set(pts),key=int);res={}
bootstrap=np.random.default_rng(20261102).integers(len(unique),size=(10000,len(unique)))
for k,rawrows in rows.items():
    a=np.array(rawrows);pat={}
    for pt in unique:
        part=a[pts==pt];t,f,n=part[:,:3].sum(0);pat[pt]=[100*t/max(1,t+f+n),200*t/max(1,2*t+f+n),*list(part[:,5:].mean(0)*100)]
    mat=np.array(list(pat.values()));t,f,n,fb,nb=a[:,:5].sum(0)
    res[k]=dict(patients=pat,mean=mat.mean(0).tolist(),sd=mat.std(0,ddof=1).tolist(),errors=[int(fb),int(f-fb),int(nb),int(n-nb)],worst=[dict(index=ids[j],patient=pts[j],sample=records[ids[j]]['sample_id'],iou=100*a[j,5],fp=int(a[j,1]),fn=int(a[j,2])) for j in np.argsort(a[:,5],kind='stable')[:5]],paired={})
for k,r in res.items():
    for base in ['F1','soft']:
        ds=np.array([np.array(r['patients'][pt][:2])-res[base]['patients'][pt][:2] for pt in unique])
        r['paired'][base]=dict(patient_deltas=dict(zip(unique,ds.tolist())),mean=ds.mean(0).tolist(),ci99=np.percentile(ds[bootstrap].mean(1),[.5,99.5],axis=0).T.tolist(),improved=(ds>0).sum(0).tolist())
put(split+'_metrics.json',res);put(split+'_binary_differences.json',diff)
if split=='train':
    assert round(res['F1']['mean'][0],2)==78.93
    chosen=[max(sorted([k for k in res if k.startswith(arm)],key=lambda k:float(k.split('_')[1])),key=lambda k:res[k]['mean'][0]) for arm in ['N1','W1','W2','W3']]
    passes=[k for k in chosen if res[k]['paired']['F1']['mean'][0]>=1 and res[k]['paired']['F1']['improved'][0]>=12]
    put('freeze.json',dict(chosen=chosen,passes=passes,selected=min(passes,key=lambda k:(-res[k]['mean'][0],-res[k]['paired']['F1']['improved'][0],k)) if passes else None,metrics_sha256=sha(p/'train_metrics.json')))
