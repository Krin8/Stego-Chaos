from pathlib import Path
import json,sys,csv,zipfile,hashlib
from functools import lru_cache
import numpy as np
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
root=out.parents[1]; rd=root/'audit/round26'; old=root/'audit/round24/stageb_v3'
sys.path.insert(0,str(old))
from score_heldout import heldout_label,sel
from infer_heldout import checked
from torch.nn import functional as F
import torch
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 p=Path(p)
 if p.stat().st_flags & 0x40000000:raise ValueError('online-only '+str(p))
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
 tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(x)+'\n');tmp.replace(p)
def verify(p,h):assert sha(p)==h,p
verify(out/'DECLARED.md',(out/'DECLARED.sha256').read_text().split()[0])
preds=rd/'ALL_PREDICTIONS.json';inventory={};folds={c:f for f in range(5) for c in sel.FOLDS[str(f)]}
assert set(folds)==sel.DEV and not sel.TEST.intersection(folds)
for a,h in checked(preds).items():
 idx=rd/f'PREDICTION_SEAL_{a}.json';verify(idx,h)
 for c,v in read(idx).items():
  assert c in folds
  r=Path.home()/'stego_scratch/round26/predictions'/a/c/'receipt.json';verify(r,v);files=read(r)['files']
  for k in (32,48,64,96):
   p=r.parent/f'K{k}.npz';verify(p,files[str(p)]);inventory[c,a,k]=str(p)
with (out/'RAW_OUTPUTS.csv').open('w') as fl:
 w=csv.writer(fl);w.writerow(['case','fold','arm','K','file','array']);w.writerows([c,folds[c],a,k,p,'cluster_ids'] for (c,a,k),p in inventory.items())
sel.HELDOUT_SEAL=sha(preds);sel.OUT=out
grid=np.arange(784,dtype=np.float32).reshape(28,28)
@lru_cache(32)
def footprint(box):
 if len(box)==3:return sel.rendering.inverse_grid(grid,{'box':box,'shape':[512,512]},mode='nearest',outside=784).astype(np.int32)
 y,x,b,r=box;native=np.full((512,512),784,np.int32);native[y:b,x:r]=F.interpolate(torch.from_numpy(grid)[None,None],size=(b-y,r-x),mode='nearest')[0,0].numpy();return native
def writecsv(name,rows):
 with (out/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
cases={}
with zipfile.ZipFile(sel.ARCH) as archive:
 for c,f in sorted(folds.items()):
  dest=out/(c+'.json')
  if dest.exists():cases[c]=read(dest);continue
  geo=checked(old/'all_slice_cases'/f'{c}.json')['boxes'];lab=heldout_label(archive,c,f)
  gt=np.zeros_like(lab,dtype=np.uint8);gt[lab==6]=1;gt[lab==1]=2;del lab
  result={}
  for a in ('W','R'):
   arrays={}
   for k in (32,48,64,96):
    with np.load(inventory[c,a,k]) as z:arrays[k]=z['cluster_ids'].reshape(-1,784)
    assert len(arrays[k])==len(gt) and arrays[k].max()<k
   hist={k:np.zeros((k+1,3),np.int64) for k in arrays}
   for i,(sl,box) in enumerate(zip(gt,geo[a],strict=True)):
    h=np.bincount((footprint(tuple(box))*3+sl).ravel(),minlength=2355).reshape(785,3)
    for k,arr in arrays.items():
     np.add.at(hist[k],arr[i],h[:784]);hist[k][-1]+=h[-1]
   for k,mat in hist.items():
    assert mat.sum()==gt.size;result[f'{a}_{k}']=mat.tolist()
  cases[c]=result;save(dest,result)
rows=[];mappings=[]
for a in ('W','R'):
 for k in (32,48,64,96):
  for f in range(5):
   cs=sel.FOLDS[str(f)];mats={c:np.array(cases[c][f'{a}_{k}']) for c in cs}
   pooled=sum(mats.values());idx,cl=linear_sum_assignment(pooled[:-1],maximize=True);ids=dict(zip(cl,idx))
   mappings.append(dict(fold=f,arm=a,K=k,background=int(ids[0]),liver=int(ids[1]),spleen=int(ids[2])))
   for c,mat in mats.items():
    for j,org in enumerate(('background','liver','spleen')):
     h=mat[ids[j]].copy()
     if j==0:h+=mat[-1]
     tp=int(h[j]);fp=int(h.sum()-tp);fn=int(mat[:,j].sum()-tp)
     rows.append(dict(case=c,fold=f,arm=a,K=k,organ=org,tp=tp,fp=fp,fn=fn,iou=tp/(tp+fp+fn) if tp+fp+fn else 1))
writecsv('MATCHING.csv',mappings);writecsv('PER_CASE.csv',rows)
lines=['# Cluster-ID evaluation | all native slices, 128 AMOS development cases','','One-to-one Hungarian matching maximizes voxel overlap after prediction. The mapping is global within each independently fitted fold and arm. Unmatched IDs receive no class credit; outside the crop is fixed background. Raw predictions are the cluster_ids arrays in RAW_OUTPUTS.csv. No prompt scores, threshold, refinement or trained head entered these predictions. K=48 and the ROI had prior development history.','','| K | Frame | Background IoU (%) | Liver IoU (%) | Spleen IoU (%) |','|---|---|---:|---:|---:|']
for k in (32,48,64,96):
 for a in ('W','R'):
  v=[100*np.mean([r['iou'] for r in rows if (r['K'],r['arm'],r['organ'])==(k,a,org)]) for org in ('background','liver','spleen')];lines.append(f"| {k} | {a} | "+' | '.join(f'{n:.4f}' for n in v)+' |')
events=[json.loads(x) for x in (out/'MEMBER_OPENS.jsonl').read_text().splitlines()]
assert len(events)==len(sel.DEV)==len(set(e['case'] for e in events))
lines+=['','W = whole frame; R = spleen region. Scores average per-case IoU. Ground truth supplies the retrospective mapping on the scored cases. This is an alignment diagnostic; it does not name a new case independently. Actual label member opens: 128 DEV, zero TEST and MRI.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines),flush=True)
