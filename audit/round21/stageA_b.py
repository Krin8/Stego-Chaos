import json,hashlib,shutil,datetime
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
A=Path(__file__).resolve().parent;R=A.parents[1];S=Path.home()/'stego_scratch/round21';OUT=S/'b_candidates';OUT.mkdir(parents=True,exist_ok=True)
DEV=sorted((R/'audit/round15/DEVELOPMENT.txt').read_text().split());TH=[.5,.4,.3,.25,.2,.15,.1];ORGS=['liver','spleen']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def gate(u):
 f=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as q:q.write(json.dumps({'unit':u,'free_GiB':f,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})+'\n')
 if f<15:raise RuntimeError('STOP below15GiB')
def largest(x):
 lab,n=ndi.label(x,np.ones((3,3,3),bool))
 if n==0:return np.zeros_like(x)
 sz=np.bincount(lab.ravel());sz[0]=0;return lab==np.argmax(sz)
def comps(x):
 lab,n=ndi.label(x,np.ones((3,3,3),bool));return [lab==i for i in range(1,n+1)]
manifest=R/'audit/round19/TEACHER_MANIFEST.json';assert sha(manifest)=='0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58'
units={}
for i,c in enumerate(DEV):
 gate('candidate '+c);src=Path.home()/'stego_scratch/round19/teachers'/c
 with np.load(src/'teacher_masks.npz') as z:hard=np.unpackbits(z['bits'],axis=-1)[...,:512].astype(bool)
 soft=np.load(src/'soft_scores.npy');out=OUT/(c+'.npz');receipt=OUT/(c+'.json')
 if out.exists() and receipt.exists():units[c]=sha(receipt);continue
 arrays={}
 for oi,org in enumerate(ORGS):
  base=hard[oi];score=np.asarray(soft[...,oi],np.float32)
  for sig,sc in [(0,score),(1,ndi.gaussian_filter1d(score,1,axis=0,mode='reflect')),(2,ndi.gaussian_filter1d(score,2,axis=0,mode='reflect'))]:
   for t in TH:
    b=sc>=t;arrays[f'S0_{t:.2f}_{org}']=np.packbits(largest(b),axis=-1)
    if sig>0:arrays[f'S1_{sig}_{t:.2f}_{org}']=np.packbits(largest(b),axis=-1)
    for arm in [2,3]:
     best=None
     for cm in comps(b):
      mass=float(sc[cm].sum());yy,xx=np.where(cm.any(0));prior=((xx>=256)&(yy>=256)) if org=='spleen' else (xx<256)
      weight=float(prior.mean()) if arm==3 and len(prior) else 1.
      key=(mass*weight,mass)
      if best is None or key>best[0]:best=(key,cm)
     q=best[1] if best else np.zeros_like(b);arrays[f'S{arm}_{sig}_{t:.2f}_{org}']=np.packbits(q,axis=-1)
 with out.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,shape=np.array(hard.shape[1:]),**arrays)
 out.with_suffix('.partial').replace(out);r={'case':c,'sha256':sha(out),'files':{out.name:sha(out)},'label_opens':0};receipt.write_text(json.dumps(r,indent=2)+'\n');units[c]=sha(receipt);print('CANDIDATES',i+1,c,flush=True)
(A/'STAGEA_B_MANIFEST.json').write_text(json.dumps({'units':units,'labels_opened':0,'script_sha256':sha(Path(__file__))},indent=2)+'\n');print('SEALED',flush=True)
