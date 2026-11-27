"""Gate b: frozen full-sort candidate reuse vs replay of earlier comparison producer."""
import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1');sys.dont_write_bytecode=True
import json,hashlib,shutil,time,datetime,ast
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from frozen_reuse import ROOT,REUSED,distances,update_nearest
OUT=Path(__file__).resolve().parent;S=Path.home()/'stego_scratch/round16';C=S/'features_third';O=S/'stageA';SCR=Path.home()/'stego_scratch/round16_v2';T=time.monotonic();HASHES={};results=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def verify(p,expected=None):
 if p.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(p))
 h=sha(p)
 if expected is not None and h!=expected:raise RuntimeError('HASH_MISMATCH '+str(p))
 HASHES[str(p)]=h;return p
def gate(unit):
 v=shutil.disk_usage(SCR).free/2**30
 with (OUT/'FREE_SPACE_ADDENDUM4.jsonl').open('a') as f:f.write(json.dumps({'unit':unit,'free_GiB':v,'utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})+'\n')
 if v<15:raise RuntimeError('STOP below15GiB')
p=ROOT/'audit/round16/stageB_preflight/check_n1_candidates.py';source=verify(p).read_text();tree=ast.parse(source)
# Execute the unchanged reference inner `if len(ids)` block, including distance arithmetic and lexsort.
node=next(n for n in ast.walk(tree) if isinstance(n,ast.If) and ast.unparse(n.test)=='len(ids)');REF=compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec')
refhash=hashlib.sha256(''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno]).encode()).hexdigest()
prior=json.loads(verify(ROOT/'audit/round16/stageB_preflight/N1_CANDIDATE_COMPARISON.json').read_text());prior_rows={(v['fold'],v['K'],v['cluster']):v for v in prior['rows']}
cache=json.loads(verify(C/'ALL_DEV_CASES.json').read_text())
# Verify each input once; all are label-free features and body indicators.
for case,e in sorted(cache['cases'].items()):
 gate('verify AMOS feature/body '+case)
 verify(C/(case+'.npy'),e['features_sha256']);verify(C/(case+'_body.npy'),e['body_sha256'])
with threadpool_limits(limits=2):
 for fid in range(5):
  for k in [8,12,16]:
   gate(f'candidate parity fold{fid} K{k}')
   base=O/'naming'/f'fold_{fid}'/f'K{k}';n=json.loads(verify(base/'naming.json').read_text());saved=json.loads(verify(base/'nearest200.json',n['nearest200_sha256']).read_text())['clusters'];cp=O/'fits'/f'fold_{fid}'/f'K{k}_centers.npy';cent=np.load(verify(cp,n['centers_sha256']),allow_pickle=False)
   best=[[] for _ in range(k)];near=[[] for _ in range(k)];gs=0
   for case in sorted(n['train_ids']):
    ft=np.load(C/(case+'.npy'),mmap_mode='r');body=np.load(C/(case+'_body.npy'),mmap_mode='r')
    for si in range(len(ft)):
     ids=np.flatnonzero(body[si]);x=ft[si,ids].astype(np.float32)
     env={'np':np,'ids':ids,'x':x,'cent':cent,'k':k,'best':best,'gs':gs};exec(REF,env)
     d=distances(ft[si].astype(np.float32),cent)
     for c in range(k):update_nearest(near,c,d,ids,gs)
     gs+=1
   checks=[]
   for c in range(k):
    expected=[(r[1],r[2]) for r in best[c]];got=[(r[1],r[2]) for r in near[c]];v1=[(r['global_slice_index'],r['patch_index']) for r in saved[c]];missing=set(expected)-set(v1);prev=prior_rows[(fid,k,c)]
    row={'fold':fid,'K':k,'cluster':c,'corrected_vs_reference_exact_ids':got==expected,'corrected_vs_reference_exact_distances':near[c]==best[c],'reproduces_prior_missing_count':len(missing)==prev['reference_patches_missing_from_saved'],'reproduces_prior_order_flag':(expected==v1)==prev['same_ordered_ids'],'max_distance_difference':max(abs(a[0]-b[0]) for a,b in zip(near[c],best[c]))};results.append(row);checks.append(row)
   dest=SCR/f'parity_candidates_fold{fid}_K{k}.json';gate('write candidate parity lists');dest.write_text(json.dumps({'corrected':near,'reference':best})+'\n');HASHES[str(dest)]=sha(dest)
   passed=all(v['corrected_vs_reference_exact_ids'] and v['reproduces_prior_missing_count'] and v['reproduces_prior_order_flag'] for v in checks)
   print('AMOS_CANDIDATES',fid,k,'pass',passed,'seconds',round(time.monotonic()-T,2),flush=True)
   data={'test':'b','pass':all(v['corrected_vs_reference_exact_ids'] and v['reproduces_prior_missing_count'] and v['reproduces_prior_order_flag'] for v in results),'clusters_checked':len(results),'rows':results,'source_reuse':REUSED,'reference_block_sha256':refhash,'input_and_list_sha256':HASHES,'label_opens':0,'seconds':time.monotonic()-T,'producer':str(Path(__file__))}
   (OUT/'AMOS_CANDIDATE_PARITY.json').write_text(json.dumps(data,indent=2)+'\n')
   if not passed:raise RuntimeError('STOP: gate b patch-list parity failed; no rerun permitted')
print('PASS gate b',len(results),time.monotonic()-T,flush=True)
