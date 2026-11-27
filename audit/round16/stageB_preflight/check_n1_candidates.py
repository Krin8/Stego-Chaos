import os
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np,json,time,hashlib
from pathlib import Path
from threadpoolctl import threadpool_limits
R=Path.cwd();S=Path.home()/'stego_scratch/round16';O=S/'stageA';C=S/'features_third';OUT=R/'audit/round16/stageB_preflight';results=[]
with threadpool_limits(limits=2):
 for fid in range(5):
  for k in [8,12,16]:
   n=json.loads((O/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json').read_text());saved=json.loads((O/'naming'/f'fold_{fid}'/f'K{k}'/'nearest200.json').read_text())['clusters'];cent=np.load(O/'fits'/f'fold_{fid}'/f'K{k}_centers.npy');best=[[] for _ in range(k)];gs=0
   for case in sorted(n['train_ids']):
    ft=np.load(C/(case+'.npy'),mmap_mode='r');body=np.load(C/(case+'_body.npy'),mmap_mode='r')
    for si in range(len(ft)):
     ids=np.flatnonzero(body[si]);x=ft[si,ids].astype(np.float32)
     if len(ids):
      d=np.maximum(0,(x*x).sum(1,keepdims=True)+(cent*cent).sum(1)[None,:]-2*x@cent.T)
      for c in range(k):
       ix=np.lexsort((ids,d[:,c]))[:200]
       best[c]=sorted(best[c]+[(float(d[j,c]),gs,int(ids[j])) for j in ix])[:200]
     gs+=1
   for c in range(k):
    expected=[(r[1],r[2]) for r in best[c]];got=[(r['global_slice_index'],r['patch_index']) for r in saved[c]];missing=set(expected)-set(got)
    results.append({'fold':fid,'K':k,'cluster':c,'reference_patches_missing_from_saved':len(missing),'same_ordered_ids':expected==got,'example_missing':list(sorted(missing))[:3]})
   print('CHECKED',fid,k,'changed',sum(r['reference_patches_missing_from_saved']>0 for r in results if r['fold']==fid and r['K']==k),flush=True)
p=OUT/'N1_CANDIDATE_COMPARISON.json';p.write_text(json.dumps({'label_opens':0,'comparison':'frozen all-body nearest200 vs sealed restricted nearest200; no naming rerun or prediction changes','clusters_checked':len(results),'clusters_with_changed_patch_sets':sum(r['reference_patches_missing_from_saved']>0 for r in results),'rows':results},indent=2)+'\n');print('COMPLETE',hashlib.sha256(p.read_bytes()).hexdigest())
