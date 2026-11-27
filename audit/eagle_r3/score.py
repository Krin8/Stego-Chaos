from pathlib import Path
import json,hashlib,time,sys
import numpy as np
from scipy import ndimage as nd
p=Path(__file__).resolve().parent;root=p.parents[1]
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(q):return json.loads(q.read_text())
def put(name,obj):(p/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
split='train'
assert sha(p/'prediction_seal.json')==(p/'prediction_seal.sha256').read_text().split()[0]
seal=load(p/'prediction_seal.json')
records=load(root/'audit/naming/image_records.json');ids=[i for i,r in enumerate(records) if r['split']=='train']
folder=p/'predictions';assert set(map(int,seal['rows']))==set(ids) and seal['label_reads']==0
for i in ids:assert sha(folder/f'{i:04d}.npz')==seal['rows'][str(i)]['sha256']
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
pts=np.array([records[i]['patient'] for i in ids]);unique=sorted(set(pts),key=int);res={}
bootstrap=np.random.default_rng(20261102).integers(len(unique),size=(10000,len(unique)))
for k,rawrows in rows.items():
    a=np.array(rawrows);pat={}
    for pt in unique:
        part=a[pts==pt];t,f,n=part[:,:3].sum(0);pat[pt]=[100*t/max(1,t+f+n),200*t/max(1,2*t+f+n),*list(part[:,5:].mean(0)*100)]
    mat=np.array(list(pat.values()));t,f,n,fb,nb=a[:,:5].sum(0)
    res[k]=dict(patients=pat,mean=mat.mean(0).tolist(),sd=mat.std(0,ddof=1).tolist(),errors=[int(fb),int(f-fb),int(nb),int(n-nb)],worst=[dict(index=ids[j],patient=pts[j],sample=records[ids[j]]['sample_id'],iou=100*a[j,5],fp=int(a[j,1]),fn=int(a[j,2])) for j in np.argsort(a[:,5],kind='stable')[:5]],paired={})
put('metrics.json',res)
