from lib import *
import numpy as np,torch,time
from torch.nn import functional as F
from residual_head import ResidualHead
from src_eagle.backbone import KeyExtractor
from src_eagle.data import CTImages
from src_eagle.utils import load_config,setup
sys.path.insert(0,str(A/'eagle_r2b'));import inherited as s
config_check()
arm,seed=sys.argv[1:];seed=int(seed);folder=P/f'{arm}_seed{seed}'
cfg=load_config(ROOT/'src_eagle/configs/ct_seed0_full.json');cfg['seed']=seed;setup(cfg)
records=read(A/'naming/image_records.json');ids=read(PF/'cue_summary.json')['ids']
assert all(records[i]['split']=='train' for i in ids) and len(ids)==1869
temp=read(A/'naming/inductive_s0_naming.json')['temperature']
prior=read(PF/'prediction_inputs.json')
cues=np.load(PF/'cues.npy');tokens=np.load(A/'improve/B2_448_features.npy',mmap_mode='r')
medoids=func(PF/'panel.py','medoids',globals());soft=func(PF/'panel.py','soft',globals())
data=CTImages(cfg);ex=KeyExtractor(cfg,'mps');models={}
out=folder/'readout';out.mkdir()
for b in steps:
 path=folder/f'batch{b:04}.pt';valid(path,read(path.with_suffix('.json'))['sha256'])
 h=ResidualHead().eval().requires_grad_(False)
 st=torch.load(path,weights_only=True,map_location='cpu');h.load_state_dict(st['model_state'])
 if not b:assert not torch.count_nonzero(h.output.weight) and not torch.count_nonzero(h.output.bias)
 models[b]=h.to('mps')
def stream():
 for start in range(0,len(ids),4):
  ix=ids[start:start+4]
  for i in ix:
   path=Path(records[i]['image'])
   if str(path) not in s.inputs:valid(path,prior[str(path)])
  k=ex(data.batch(ix))
  t=torch.cat([F.normalize(torch.from_numpy(tokens[i].copy()).reshape(28,28,768).permute(2,0,1)[None],dim=1) for i in ix])
  gpu=t.to('mps')
  zz={b:(models[b](gpu,k).cpu() if b else torch.cat([F.normalize(F.normalize(torch.from_numpy(tokens[i].copy()).reshape(28,28,768).permute(2,0,1)[None],dim=1)+0.,dim=1) for i in ix])).permute(0,2,3,1).reshape(-1,784,768).numpy() for b in steps}
  for j,i in enumerate(ix):yield start+j,i,{b:v[j] for b,v in zz.items()}
sums=np.zeros((len(steps),9,768),'d');ns=np.zeros(9,int)
with torch.inference_mode():
 for j,i,zz in stream():
  for l,b in enumerate(steps):
   m,idx=medoids(zz[b],cues[j]);sums[l]+=m
   if l==0:ns+=idx>=0
  if (j+1)%400==0:print('prototype fit',arm,seed,j+1,flush=True)
 present=ns>0;centers=sums[:,present]/ns[present][None,:,None];centers=(centers/np.linalg.norm(centers,axis=2,keepdims=True)).astype('f')
 valid(PF/'prototypes.npy',read(PF/'e0_seal.json')['ingredients']['prototypes.npy'])
 assert np.array_equal(centers[0],np.load(PF/'prototypes.npy')[1]),'batch-0 prototype parity'
 np.save(out/'centers.npy',centers)
 liver=int(np.flatnonzero(np.flatnonzero(present)==8)[0]);take=np.arange(224)*512//224
 ref=read(A/'eagle_r4/grid_seal.json')['rows']
 # Accumulate packed predictions in memory for this run only; compress for preservation.
 masks=np.empty((5,7,len(ids),224*224//8),np.uint8);agree=np.zeros((5,7,16,2),np.int64)
 pts=sorted({records[i]['patient'] for i in ids},key=int)
 for j,i,zz in stream():
  r=records[i];im=s.image(r['image']);assert s.inputs[str(Path(r['image']))]==prior[str(Path(r['image']))]
  path=A/'eagle_r4/grid'/f'{i:04d}.npz';valid(path,ref[str(i)]['sha256'])
  with np.load(path) as z:teacher=z['T1_0.30']
  pt=pts.index(r['patient'])
  for l,b in enumerate(steps):
   field=soft(zz[b],centers[l])[:,liver].reshape(28,28);v=s.guided(im,s.inverse(field,r['box']))
   for a,t in enumerate(taus):
    pred=np.packbits(s.finish(v>=float(t))[np.ix_(take,take)]);masks[l,a,j]=pred
    agree[l,a,pt]+=[int(np.unpackbits(pred&teacher).sum()),int(np.unpackbits(pred|teacher).sum())]
  if (j+1)%200==0:print('predict',arm,seed,j+1,flush=True)
 for l,b in enumerate(steps):
  np.savez_compressed(out/f'{b:04}.npz',masks=masks[l])
 put(out/'agreement.json',{str(b):{t:{pt:float(100*inter/max(1,union)) for pt,(inter,union) in zip(pts,agree[l,k])} for k,t in enumerate(taus)} for l,b in enumerate(steps)})
ex.close()
put(out/'seal.json',dict(ids=ids,taus=taus,steps=steps,labels=0,files={f.name:sha(f) for f in out.iterdir() if f.is_file()}));seal(out/'seal.json')
