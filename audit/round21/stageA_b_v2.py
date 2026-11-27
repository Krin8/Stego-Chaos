import json,hashlib,shutil,datetime
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
A=Path(__file__).resolve().parent;R=A.parents[1];S=Path.home()/'stego_scratch/round21';OUT=S/'b_candidates_v2';OUT.mkdir(parents=True,exist_ok=True)
DEV=sorted((R/'audit/round15/DEVELOPMENT.txt').read_text().split());TH=[.5,.4,.3,.25,.2,.15,.1];ORGS=['liver','spleen']
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def gate(u):
 f=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as q:q.write(json.dumps({'unit':'v2 '+u,'free_GiB':f,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})+'\n')
 if f<15:raise RuntimeError('STOP below15GiB')
def largest(x):
 lab,n=ndi.label(x,np.ones((3,3,3),bool))
 if n==0:return np.zeros_like(x)
 sz=np.bincount(lab.ravel());sz[0]=0;return lab==np.argmax(sz)
def comps(x):
 lab,n=ndi.label(x,np.ones((3,3,3),bool));return [lab==i for i in range(1,n+1)]
def choose(b,sc,org,arm):
 lab,n=ndi.label(b,np.ones((3,3,3),bool))
 if not n:return np.zeros_like(b)
 mass=np.bincount(lab.ravel(),weights=sc.ravel(),minlength=n+1)
 yy,xx=np.mgrid[:b.shape[1],:b.shape[2]]
 pv=((xx>=256)&(yy>=256))[None] if org=='spleen' else (xx<256)[None]
 inside=np.bincount(lab.ravel(),weights=np.broadcast_to(pv,b.shape).ravel(),minlength=n+1)
 size=np.bincount(lab.ravel(),minlength=n+1)
 score=mass.copy()
 if arm==3:score*=inside/np.maximum(size,1)
 return lab==int(np.argmax(score[1:])+1)
units={}
for i,c in enumerate(DEV):
 gate('candidate '+c);src=Path.home()/'stego_scratch/round19/teachers'/c;clean=Path.home()/'stego_scratch/round20/cleanup'/c
 with np.load(clean/'liver_B1.npz') as z:shape=tuple(z['shape']);base=[]
 for org in ORGS:
  with np.load(clean/(org+'_B1.npz')) as z:base.append(np.unpackbits(z['bits'],axis=-1)[...,:512].astype(bool))
 soft=np.load(src/'soft_scores.npy');score=np.stack([ndi.zoom(soft[...,oi],(1,512/56,512/56),order=1) for oi in range(2)])
 out=OUT/(c+'.npz');receipt=OUT/(c+'.json');arrays={}
 for oi,org in enumerate(ORGS):
  for sig,sc in [(0,score[oi]),(1,ndi.gaussian_filter1d(score[oi],1,axis=0,mode='reflect')),(2,ndi.gaussian_filter1d(score[oi],2,axis=0,mode='reflect'))]:
   for t in TH:
    b=sc>=t;arrays[f'S0_{t:.2f}_{org}']=np.packbits(base[oi],axis=-1)
    if sig>0:arrays[f'S1_{sig}_{t:.2f}_{org}']=np.packbits(largest(b),axis=-1)
    for arm in [2,3]:arrays[f'S{arm}_0_{t:.2f}_{org}']=np.packbits(choose(b,sc,org,arm),axis=-1)
 with out.with_suffix('.partial').open('wb') as f:np.savez_compressed(f,shape=np.array(shape),**arrays)
 out.with_suffix('.partial').replace(out);receipt.write_text(json.dumps({'case':c,'sha256':sha(out),'files':{out.name:sha(out)},'label_opens':0},indent=2)+'\n');units[c]=sha(receipt);print('V2',i+1,c,flush=True)
(A/'STAGEA_B_V2_MANIFEST.json').write_text(json.dumps({'units':units,'labels_opened':0,'source':'Round20 B1 native masks','script_sha256':sha(Path(__file__))},indent=2)+'\n');print('V2_SEALED',flush=True)
