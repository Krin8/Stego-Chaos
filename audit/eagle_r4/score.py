from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
from scipy import ndimage as nd
p=Path(__file__).resolve().parent
stage=sys.argv[1]
assert stage in ('first','grid')
def read(q):return json.loads(q.read_text())
def put(q,x):q.write_text(json.dumps(x,indent=1,allow_nan=False))
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def scores(a):
    t,f,n=a[:,:3].sum(0);return [100*t/max(1,t+f+n),200*t/max(1,2*t+f+n)]
seal=p/(stage+'_seal.json');assert sha(seal)==(p/(stage+'_seal.sha256')).read_text().split()[0]
rows=read(seal)['rows'];records=read(p.parent/'naming/image_records.json')
ids=[i for i,r in enumerate(records) if r['split']=='train'];assert set(ids)==set(map(int,rows))
patients=np.array([records[i]['patient'] for i in ids]);pts=sorted(set(patients),key=int);assert len(pts)==16
for i in ids:assert sha(p/stage/f'{i:04d}.npz')==rows[str(i)]['sha256']
arrays={};path=p.parent/'improve/scoring_masks_224.npy'
with (p/(stage+'_label_reads.jsonl')).open('x') as log,path.open('rb',buffering=0) as f:
    def record(obj):log.write(json.dumps(obj)+'\n');log.flush()
    assert np.lib.format.read_magic(f)==(1,0)
    shape,order,dt=np.lib.format.read_array_header_1_0(f);assert shape==(len(records),224,224) and not order and dt==np.uint8
    start=f.tell();f.seek(0);header=f.read(start);record(dict(path=str(path),header_bytes=start,sha256=hashlib.sha256(header).hexdigest()))
    for i in ids:
        assert records[i]['split']=='train'
        pos=start+i*224**2;f.seek(pos);raw=f.read(224**2);assert len(raw)==224**2
        record(dict(index=i,patient=records[i]['patient'],offset=pos,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        y=np.frombuffer(raw,np.uint8).reshape(224,224)>0
        if stage=='grid':
            edge=y&~nd.binary_erosion(y,np.ones((3,3)))
            band=nd.distance_transform_edt(~edge)<=8 if edge.any() else np.zeros_like(y)
        with np.load(p/stage/f'{i:04d}.npz') as z:
            for key in z.files:
                m=np.unpackbits(z[key]).reshape(y.shape).astype(bool)
                fp=m&~y;fn=y&~m
                arrays.setdefault(key,[]).append([int((m&y).sum()),int(fp.sum()),int(fn.sum()),int((fp&band).sum()) if stage=='grid' else 0,int((fn&band).sum()) if stage=='grid' else 0])
res={}
for k,lst in arrays.items():
    a=np.array(lst);pat={str(pt):scores(a[patients==pt]) for pt in pts};values=np.array(list(pat.values()))
    res[k]=dict(patients=pat,mean=values.mean(0).tolist(),sd=values.std(0,ddof=1).tolist())
    if stage=='first':continue
    t,f,n,fb,nb=a.T;area=t+n;empty=area==0;cut=np.quantile(area,[1/3,2/3])
    tert={};iou=100*t/np.maximum(1,t+f+n)
    for name,mask in [('tiny',area<=cut[0]),('medium',(area>cut[0])&(area<=cut[1])),('large',area>cut[1])]:
        subset=[scores(a[mask&(patients==pt)]) for pt in pts if (mask&(patients==pt)).any()]
        tert[name]=dict(n=int(mask.sum()),patients=len(subset),mean=np.mean(subset,axis=0).tolist())
    res[k].update(errors=[int(b.sum()) for b in (fb,f-fb,nb,n-nb)],empty=[int(empty.sum()),int((empty&(f>0)).sum()),int(f[empty].sum())],area_cut=cut.tolist(),strata=tert,worst=[dict(sample=records[ids[j]]['sample_id'],index=ids[j],iou=float(iou[j]),fp=int(f[j]),fn=int(n[j])) for j in np.argsort(iou,kind='stable')[:5]])
if stage=='first':
    actual=res['T1_0.30']['mean'][0];target=read(p.parent/'eagle_r3/metrics.json')['D2_0.30']['mean'][0]
    ok=round(actual,2)==85.57 and abs(target-actual)<=.001
    put(p/'first_check.json',dict(passed=bool(ok),replay=actual,r3=target,abs_error=abs(actual-target),identical_masks=len(ids),patients=res['T1_0.30']['patients']))
    assert ok,(actual,target)
else:
    put(p/'metrics.json',res)
