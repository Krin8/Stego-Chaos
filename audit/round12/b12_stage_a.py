"""Generate resident CT B12/N3 threshold masks without opening scores or labels."""
import ast
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi

out = Path(__file__).resolve().parent
root = out.parents[1]
audit = out.parent
names = audit/'naming'
features_path = audit/'improve/B2_448_features.npy'
source = audit/'final_pipeline/segment_ct.py'
center_file = audit/'final_pipeline_n3/inductive_seed0_centers.npy'
def sha(p):
    assert not p.stat().st_flags & 0x40000000, p
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    assert not p.stat().st_flags & 0x40000000, p
    return json.loads(p.read_text())
def save(p,v):
    p.write_text(json.dumps(v,indent=1)+'\n')
def guard(event,args):
    if event=='socket.connect': raise RuntimeError('network')
    if event!='open' or not isinstance(args[0],(bytes,str)): return
    p=Path(args[0]).resolve()
    if root not in p.parents or out in p.parents:return
    if p not in allowed and not (p.suffix=='.png' and p.parent.name=='images'): raise RuntimeError(str(p))
    if p.stat().st_flags & 0x40000000:raise RuntimeError('offline '+str(p))
allowed={p.resolve() for p in [features_path,center_file,source]+[names/s for s in ['stageA_manifest.json','stageA_manifest.sha256','inductive_s0_naming.json','image_records.json']]}
sys.addaudithook(guard)
assert sha(out/'DECLARED.md')==(out/'DECLARED.sha256').read_text().split()[0]
manifest_file=names/'stageA_manifest.json'
assert sha(manifest_file)==(names/'stageA_manifest.sha256').read_text().split()[0]
m=read(manifest_file)
for s in ['image_records.json','inductive_s0_naming.json']:
    assert sha(names/s)==m['output_sha256'][s]
r=read(names/'image_records.json');n=read(names/'inductive_s0_naming.json')
c=np.load(center_file);s=n['N3']['selected_cluster']
assert sha(center_file)==n['centers_source_sha256']
feat=np.load(features_path,mmap_mode='r');assert len(feat)==len(r)
ns=dict(np=np,torch=torch,F=F,ndi=ndi)
for node in ast.parse(source.read_text()).body:
    if isinstance(node,ast.FunctionDef) and node.name in {'distances','inverse_grid','guided','largest','predict_features'}:
        exec(compile(ast.Module([node],[]),str(source),'exec'),ns)
step=[.50,.40,.30,.25,.20,.15];y,x=np.mgrid[-3:4,-3:4];disk=x*x+y*y<=9
torch.set_num_threads(2)
dest=out/'stage_a_partial_b12';dest.mkdir(exist_ok=True)
outputs=[];missing=[];verified=set()
for i,row in enumerate(r):
    p=Path(row['image'])
    if p.stat().st_flags&0x40000000:
        missing.append(row['sample_id']);continue
    with Image.open(p) as im: image=np.array(im,np.float32)/65535.
    ds=ns['distances'](feat[i],c)
    z=-(ds-ds.min(1,keepdims=True))/n['temperature'];w=np.exp(z);w/=w.sum(1,keepdims=True)
    field=w[:,[s]].sum(1).reshape(28,28) if s is not None else np.zeros((28,28),np.float32)
    field=ns['guided'](image,ns['inverse_grid'](field,row,'bilinear',0))
    pm=[]
    for t in step:
        mask=ndi.binary_fill_holes(ns['largest'](field>=t,np.ones((3,3),int)))
        pm.append(ndi.binary_closing(np.pad(mask,3),structure=disk)[3:-3,3:-3])
    if row['patient'] not in verified:
        _,base=ns['predict_features'](feat[i],image,row,c,dict(liver_clusters=[s] if s is not None else [],temperature=n['temperature']))
        assert np.array_equal(base,pm[0])
        verified.add(row['patient'])
    target=dest/(row['stem']+'.npz')
    np.savez_compressed(target,masks=np.packbits(np.stack(pm),axis=-1))
    outputs.append(dict(index=i,sample=row['sample_id'],patient=row['patient'],path=target.name,sha256=sha(target),image_sha256=sha(p)))
    if i%200==0:print(i,flush=True)
save(out/'partial_b12_manifest.json',dict(status='partial' if missing else 'B12 complete; other arms still required',threshold_order=step,shape=[6,512,512],packbits_axis=-1,threshold_05_parity_patients=sorted(verified,key=int),inputs={str(p.relative_to(root)):sha(p) for p in allowed},naming=s,outputs=outputs,missing=missing,ground_truth_reads=0))
