"""Label-free frozen CHAOS candidates and synthetic cutoff parity. No model run."""
import os,sys
os.environ.update(OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
import json,hashlib,shutil,time,datetime
from pathlib import Path
import numpy as np
from frozen_reuse import ROOT,REUSED,distances,update_nearest,update_sums
OUT=Path(__file__).resolve().parent;SCR=Path.home()/'stego_scratch/round16_v2';READS={};T=time.monotonic()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def local(p,expected=None):
 p=Path(p)
 if getattr(p.stat(),'st_flags',0)&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(p))
 h=sha(p)
 if expected is not None and h!=expected:raise RuntimeError('HASH_MISMATCH '+str(p))
 READS[str(p)]=h;return p
def space(unit):
 f=shutil.disk_usage(SCR).free/2**30
 with (OUT/'FREE_SPACE_ADDENDUM4.jsonl').open('a') as q:q.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'unit':unit,'free_GiB':f})+'\n')
 if f<15:raise RuntimeError('STOP below15GiB')
def dump(name,data):
 space('write '+name);(OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
space('cached parity tests')
# c: assignment membership is deliberately13, but candidates are ALL eligible patches.
d=np.arange(300,dtype=np.float32)[:,None];body=np.arange(300);assigned=np.arange(13);near=[[]];update_nearest(near,0,d,body,0)
c={'assigned_body_patches':len(assigned),'eligible_body_patches':len(body),'selected':len(near[0]),'pass':len(near[0])==200}
# h: ties straddle the truncation boundary and span two images; input is unsorted.
d=np.full((300,1),.5,np.float32);d[:190]=.1;near=[[]]
for i in [2,0,1]:update_nearest(near,0,d,np.arange(299,-1,-1),i)
expected=sorted((float(d[t,0]),i,t) for i in [2,0,1] for t in range(300))[:200]
h={'pass':near[0]==expected,'candidate_count':900,'selected':len(near[0]),'cross_image_ties':True}
dump('SYNTHETIC_PARITY.json',{'c':c,'h':h,'producer':str(Path(__file__)),'source_reuse':REUSED,'label_opens':0})
if not c['pass'] or not h['pass']:raise RuntimeError('STOP synthetic parity failed')
n=ROOT/'audit/naming';manifest=json.loads(local(n/'stageA_manifest.json').read_text());outputs=manifest['output_sha256']
def frozen(name):return local(n/name,outputs[name])
rr=json.loads(frozen('image_records.json').read_text());saved=json.loads(frozen('inductive_s0_naming.json').read_text());cent=np.load(frozen('inductive_s0_centers.npy'),allow_pickle=False);geom=np.load(frozen('body_patch_geometry.npy'),mmap_mode='r')
# Features are explicitly normalized float32 in the frozen CHAOS artifact.
f=np.load(local(ROOT/'audit/improve/B2_448_features.npy'),mmap_mode='r');nearest=[[] for _ in range(8)];sums=np.zeros((8,4),np.float64)
for i,r in enumerate(rr):
 if r['split']!='train':continue
 space('CHAOS cached candidate/statistics image '+str(i))
 d=distances(f[i],cent);assignment=d.argmin(1);body_tokens=np.flatnonzero(geom[i,:,0]>0)
 for cl in range(8):
  use=np.flatnonzero((assignment==cl)&(geom[i,:,0]>0));update_sums(sums,cl,geom,i,use);update_nearest(nearest,cl,d,body_tokens,i)
 if i%200==0:print('CHAOS_PARITY',i,round(time.monotonic()-T,2),flush=True)
a_rows=[];stats=[]
for cl in range(8):
 got=nearest[cl];ref=[(v['distance'],v['image_index'],v['patch_index']) for v in saved['nearest'][cl]]
 a_rows.append({'cluster':cl,'exact_tuples':got==ref,'exact_ids':[(v[1],v[2]) for v in got]==[(v[1],v[2]) for v in ref],'max_distance_difference':float(max(abs(x[0]-y[0]) for x,y in zip(got,ref)))})
 count=sums[cl,0];x,y,hu=sums[cl,1:]/count
 stats.append(dict(cluster=cl,body_patches=int(count),area=float(count/sums[:,0].sum()),centroid_x=float(x),centroid_y=float(y),mean_HU=float(hu),candidate=bool(x<.5 and y<.6 and 40<=hu<=180)))
candidates=[r for r in stats if r['candidate']];winner=max(candidates,key=lambda r:r['area'])['cluster'] if candidates else None
result={'producer':str(Path(__file__)),'a_patch_list':{'pass':all(r['exact_tuples'] for r in a_rows),'rows':a_rows},'f_cached_statistics_only':{'pass':stats==saved['N2']['clusters'] and winner==saved['N2']['selected_cluster'],'winner':winner,'saved_winner':saved['N2']['selected_cluster'],'raw_geometry_reconstruction':'NOT RUN; this only verifies exact frozen accumulation on saved geometry'},'source_reuse':REUSED,'input_sha256':READS,'label_opens':0,'seconds':time.monotonic()-T}
dump('CHAOS_CACHED_PARITY.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['input_sha256','source_reuse']}),flush=True)
if not result['a_patch_list']['pass'] or not result['f_cached_statistics_only']['pass']:raise RuntimeError('STOP: frozen cached parity mismatch; no rerun permitted')
