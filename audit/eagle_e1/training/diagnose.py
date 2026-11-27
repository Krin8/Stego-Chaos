"""Exercise T0 fixed train200 snapshot readouts at the E0 baseline; preserve width only."""
from pathlib import Path
import ast,sys,hashlib,json,time
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score
from types import SimpleNamespace
from lib import P,G,PF,ROOT,verified,valid
arm,seed,step=sys.argv[1:];step=int(step);folder=P/f'{arm}_seed{seed}'
p=folder/f'diagnostic{step:04}';p.mkdir()
root=ROOT;audit=root/'audit'
from residual_head import ResidualHead
sys.path.insert(0,str(root))
from src_eagle.reference import _ns,CorrespondenceLoss
from src2.preprocessing import inverse_grid,crop_image
from src2.metrics import scores,aggregate
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(f,obj):(p/f).write_text(json.dumps(obj,indent=1,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
def read(path):return json.loads(path.read_text())
def func(path,name,adapt=False):
 text=path.read_text()
 if adapt:
  assert text.count('reshape(-1,28,28,512)')==1
  text=text.replace('reshape(-1,28,28,512)','reshape(-1,28,28,arr.shape[-1])')
 node=next(n for n in ast.parse(text).body if getattr(n,'name','')==name)
 ns=dict(globals());exec(compile(ast.Module([node],[]),str(path),'exec'),ns);return ns[name]
dep=verified(folder/'readout/seal.json');valid(folder/'readout'/f'{step:04}.npz',dep['files'][f'{step:04}.npz'])
ck=folder/f'batch{step:04}.pt';valid(ck,read(ck.with_suffix('.json'))['sha256'])
h=ResidualHead().eval().requires_grad_(False);h.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model_state'])
start=time.monotonic();torch.set_num_threads(2)
plan=read(audit/'eagle_diag/feature_plan.json');records=read(audit/'naming/image_records.json')
inputs=read(PF/'prediction_inputs.json');path=audit/'improve/B2_448_features.npy';assert sha(path)==inputs[str(path)]
arr=np.load(path,mmap_mode='r');ids=plan['anchors'];lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
needed=set(ids+plan['randoms']);assert all(records[i]['split']=='train' for i in needed)
keypath=audit/'eagle_diag/sample_keys.npy';valid(keypath,inputs[str(keypath)]);keys=np.load(keypath,mmap_mode='r')
codes=np.zeros((len(lookup),784,768),'f')
for i in sorted(needed):
 t=torch.from_numpy(arr[i].copy()).reshape(28,28,768).permute(2,0,1)[None]
 k=torch.from_numpy(keys[lookup[i]].copy()).reshape(28,28,2304).permute(2,0,1)[None]
 codes[lookup[i]]=h(F.normalize(t,dim=1),k)[0].permute(1,2,0).reshape(784,768).numpy()
kmeans=KMeans(n_clusters=8,n_init=3,random_state=0,max_iter=100,tol=.0001,algorithm='lloyd')
grid=kmeans.fit_predict(np.ascontiguousarray(codes[[lookup[i] for i in ids]]).reshape(-1,768)).reshape(200,28,28)
q=p/'e0_monitor_k8.npy';np.save(q,grid);(p/'e0_monitor_k8.sha256').write_text(sha(q)+'  '+q.name+'\n')
source=audit/'improve/scoring_masks_native.npy';target={}
with source.open('rb',buffering=0) as f,(p/'monitor_label_reads.jsonl').open('x') as log:
 assert np.lib.format.read_magic(f)==(1,0)
 shape,order,dt=np.lib.format.read_array_header_1_0(f);assert shape==(len(records),512,512) and not order and dt==np.uint8
 offset=f.tell();f.seek(0);header=f.read(offset);log.write(json.dumps(dict(path=str(source),header_bytes=offset,sha256=hashlib.sha256(header).hexdigest()))+'\n')
 for i in sorted(needed):
  assert records[i]['split']=='train' and i<1869
  off=offset+i*512**2;f.seek(off);raw=f.read(512**2);assert len(raw)==512**2
  log.write(json.dumps(dict(index=i,patient=records[i]['patient'],bytes=len(raw),offset=off,sha256=hashlib.sha256(raw).hexdigest()))+'\n');log.flush()
  target[i]=np.frombuffer(raw,np.uint8).reshape(512,512)
refscore=func(audit/'scratch/forensics/common.py','scores')
scorefn=func(audit/'eagle_diag/train_representations.py','score_grids')
oracle=scorefn(grid)
cfg=read(root/'src_eagle/configs/ct_seed0_full.json')
metrics=func(gate_src:=audit/'eagle_e1/copied/readout.py','code_metrics',True)(codes,plan,records,target,cfg)
put('monitor.json',dict(**metrics,k8_oracle_iou=oracle['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean']*100,k8_usage=(np.bincount(grid.ravel(),minlength=8)/grid.size).tolist(),seconds=time.monotonic()-start,unique_rows=len(needed),width=768,inputs={str(x):sha(x) for x in [gate_src,root/'src2/preprocessing.py',root/'src2/metrics.py',root/'src_eagle/reference.py',root/'src_eagle/vendor/modules.py',root/'src_eagle/configs/ct_seed0_full.json',audit/'eagle_diag/train_representations.py',audit/'scratch/forensics/common.py',Path(__file__)]}))
