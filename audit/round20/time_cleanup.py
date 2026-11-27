import json,time,shutil
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
A=Path(__file__).resolve().parent;S=Path.home()/'stego_scratch/round19/teachers'
v=json.loads((A/'INPUT_VERIFICATION.json').read_text());cases=sorted(v['units'],key=lambda c:(v['units'][c]['slices'],c));c=cases[len(cases)//2]
assert shutil.disk_usage(S).free/2**30>=15
with np.load(S/c/'teacher_masks.npz') as a:p=np.unpackbits(a['bits'],axis=-1)[...,:512].astype(bool)
soft=np.load(S/c/'soft_scores.npy',mmap_mode='r');start=time.monotonic();n=0
def largest(x):
 lab,count=ndi.label(x,structure=np.ones((3,3,3)));sizes=np.bincount(lab.ravel());sizes[0]=0
 return lab==sizes.argmax() if count else np.zeros_like(x)
for oi in range(2):
 assert shutil.disk_usage(S).free/2**30>=15
 largest(p[oi]);n+=1
 for kind in ['soft','area']:
  e=soft[...,oi].max((1,2)) if kind=='soft' else p[oi].sum((1,2))
  for r in [.5,.6,.7,.8,.9]:
   q=largest(p[oi] & (e>=r*e.max())[:,None,None]);n+=1
   for radius in [0,1,2]:
    if radius:
     z,y,x=np.mgrid[-radius:radius+1,-radius:radius+1,-radius:radius+1];ball=z*z+y*y+x*x<=radius*radius
     ndi.binary_closing(np.pad(q,radius),structure=ball)[radius:-radius,radius:-radius,radius:-radius]
    n+=1
elapsed=time.monotonic()-start;total=sum(x['slices'] for x in v['units'].values());seconds_per_slice=elapsed/p.shape[1]
out=dict(case=c,slices=p.shape[1],seconds=elapsed,settings=n,projection_hours=seconds_per_slice*total/3600,scope='all slices, both organs, all B candidates; excludes scoring and disk writes',labels_opened=0,free_GiB=shutil.disk_usage(S).free/2**30)
(A/'CLEANUP_TIMING.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
