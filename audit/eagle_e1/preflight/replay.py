"""Independent E0 prototype re-fit and output parity for both requested operating points."""
from pathlib import Path
import sys,hashlib,json,time
import numpy as np
import torch
p=Path(__file__).resolve().parent;root=p.parents[2];audit=root/'audit'
sys.path.insert(0,str(audit/'eagle_r2b'));import inherited as s
def sha(q):
 with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(q):return json.loads(q.read_text())
start=time.monotonic();torch.set_num_threads(2)
seal=p/'e0_seal.json';assert sha(seal)==(p/'e0_seal.sha256').read_text().split()[0];d=read(seal)
for q,v in d['ingredients'].items():assert sha(p/q)==v
inputs=read(p/'prediction_inputs.json');recs=read(audit/'naming/image_records.json')
file=audit/'improve/B2_448_features.npy';assert sha(file)==inputs[str(file)]
x=np.load(file,mmap_mode='r');ids=read(p/'cue_summary.json')['ids'];cs=np.load(p/'cues.npy')
def row(i):
 return torch.nn.functional.normalize(torch.from_numpy(x[i].copy()).view(28,28,768).permute(2,0,1)[None],dim=1)[0].permute(1,2,0).reshape(784,768).numpy()
means=[[] for k in range(9)]
for j,i in enumerate(ids):
 assert recs[i]['split']=='train'
 t=row(i)
 for k in np.unique(cs[j]):
  if k==9:continue
  group=t[cs[j].ravel()==k];v=group.astype(np.float64);squares=np.sum(v*v,axis=1)
  dist=np.sqrt(np.maximum(0,squares[:,None]+squares[None,:]-2*(v@v.T)));np.fill_diagonal(dist,0)
  means[k].append(group[np.argmin(dist.sum(1))])
proto=np.array([np.array(g,dtype='d').mean(0) for g in means if len(g)])
proto=(proto/np.linalg.norm(proto,axis=1,keepdims=True)).astype('f')
original=np.load(p/'prototypes.npy')[0]
param=read(audit/'naming/inductive_s0_naming.json');temp=param['temperature']
tau=read(p/'e0_decision.json')['selected'];targets=sorted({'0.30',tau});diffs={k:0 for k in targets}
take=np.arange(224)*512//224
for i in ids:
 r=recs[i];a=row(i).astype('d');b=proto.astype('d')
 ds=np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*a@b.T
 z=np.exp(-(ds-ds.min(1,keepdims=True))/temp);prob=(z[:,-1]/z.sum(1)).astype('f').reshape(28,28)
 im=s.image(r['image']);assert s.inputs[str(Path(r['image']))]==inputs[str(Path(r['image']))]
 guided=s.guided(im,s.inverse(prob,r['box']))
 src=p/'e0_masks'/f'{i:04d}.npz';assert sha(src)==d['rows'][str(i)]
 with np.load(src) as masks:
  for k in targets:
   replay=s.finish(guided>=float(k))
   diffs[k]+=int(np.unpackbits(np.packbits(replay[np.ix_(take,take)])^masks[k]).sum())
(p/'e0_replay.json').write_text(json.dumps(dict(slices=len(ids),center_max_error=float(np.max(np.abs(proto-original))),different_pixels=diffs,seconds=time.monotonic()-start,labels=0),indent=1))
