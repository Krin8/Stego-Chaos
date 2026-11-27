from pathlib import Path
import json,hashlib,shutil
import numpy as np
out=Path(__file__).resolve().parent;root=out.parents[1];old=root/'audit/round24';a=old/'stagea_rerun_v3'
def read(p):return json.loads(Path(p).read_text())
def digest(p):
 p=Path(p);assert not p.stat().st_flags & 0x40000000
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):assert digest(p)==h,p
def save(name,data):(out/name).write_text(json.dumps(data,indent=2)+'\n')
def gate(unit):
 free=shutil.disk_usage(Path.home()/'stego_scratch/round27').free/2**30
 with (out/'SPACE.jsonl').open('a') as fl:print(json.dumps(dict(unit=unit,free_GiB=free)),file=fl)
 assert free>=15
assert read(out/'FIRST_CHECK.json')['passed']
gate('verify upstream seals')
train=old/'RUN24_TRAINING_SEAL.json';check(train,'79cd8fc66aa18992adcd540dc006e2c6e9af61ff41bde4aa6f139a8807e39f3d')
seal=a/'STAGEA_V3_SEAL.json';check(seal,'bc88746c7cb95745bd1e1464fb089c46bbea4f7e16fe31ea69936058eefde84d')
man=a/'ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json';check(man,read(seal)['sha256'][str(man)])
dev=set((root/'audit/round15/DEVELOPMENT.txt').read_text().split())
folds=read(Path.home()/'stego_scratch/round16_v2/fold_membership.json')['folds']
provenance=[]
for f in range(5):
 gate('checkpoint provenance '+str(f))
 u=next(v for v in read(train)['training_units'] if (v['arm'],v['batch'],v['fold'])==('W',1000,f))
 check(u['checkpoint'],u['checkpoint_sha256']);check(u['sidecar'],u['sidecar_sha256'])
 fit=read(old/f'candidate_fits/fold_{f}_W_fit_index.json')
 assert set(fit['training_cases'])==dev-set(folds[str(f)])
 assert read(u['sidecar'])['labels_opened']==0
 provenance.append(dict(**u,outer_training_cases=sorted(dev-set(folds[str(f)])),heldout_cases=folds[str(f)],source='Round 24 sealed training',new_optimizer_steps=0))
save('CHECKPOINT_PROVENANCE.json',provenance)
f=0;gate('B12 W K48 fold0 parity')
u=next(v for v in read(man)['units'] if v['fold']==0 and v['arm']=='W');check(u['index_path'],u['index_sha256'])
rows=read(u['index_path'])['maps'];rec=[];arrays=[]
for b in (0,1000):
 d=Path.home()/f'stego_scratch/round24/candidate_fits/fold_0/W/batch{b:04d}';p=d/'K48_centers.npy';info=read(d/'K48_fit.json')
 fit=read(old/'candidate_fits/fold_0_W_fit_index.json');check(d/'K48_fit.json',fit['fits_sha256'][str(d/'K48_fit.json')]);check(p,info['centers_sha256'])
 cited=[v for v in rows if v['K']==48 and v['snapshot']==b]
 assert {v['case'] for v in cited}==dev and {v['center_sha256'] for v in cited}=={digest(p)}
 if b:assert info['head_checkpoint_sha256']==provenance[0]['checkpoint_sha256']
 rec.append(info);arrays.append(np.load(p))
x,y=arrays;assert x.shape==y.shape==(48,768) and x.dtype==y.dtype==np.float32
assert rec[0]['sample_ids_sha256']==rec[1]['sample_ids_sha256'] and rec[0]['kmeans']==rec[1]['kmeans']
delta=abs(x.astype(float)-y);result=dict(fold=f,K=48,trained_batch=1000,unequal_words=int(np.count_nonzero(x.view(np.uint32)!=y.view(np.uint32))),total_words=x.size,maximum_abs_delta=float(delta.max()),mean_abs_delta=float(delta.mean()),affected_centres=int(np.any(x.view(np.uint32)!=y.view(np.uint32),axis=1).sum()),sample_indices_match=True,fit_receipts=rec)
save('PARITY.json',result);print(result['unequal_words'],result['maximum_abs_delta'])
