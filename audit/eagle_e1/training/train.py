"""Twenty optimizer-free real forward/backward dry batches; never fit weights."""
from lib import P,PF,ROOT,config_check,put,valid
from pathlib import Path
import os,sys,hashlib,json,time,subprocess,traceback,random,ast
p=PF;gate=P.parent;root=ROOT
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MPLCONFIGDIR=str(P/'mpl'),TORCHINDUCTOR_CACHE_DIR=str(P/'torch_cache'))
import tempfile
tempfile.tempdir=str(P)
sys.path[:0]=[str(root),str(gate)]
import torch,numpy as np
from types import SimpleNamespace
from torch.nn import functional as F
from residual_head import ResidualHead
from src_eagle.backbone import KeyExtractor
from src_eagle.data import CTImages
from src_eagle.utils import load_config,setup,labels_closed
from src_eagle.reference import CorrespondenceLoss,ObjectNCE
def sha(q):
 with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(q):return json.loads(q.read_text())
hashes={}
def track(q):
 if str(q) not in hashes:hashes[str(q)]=sha(q)
 return q
def statemodel(m):return [hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for v in m.parameters()]
def checkjobs():
 import re
 text=subprocess.check_output(['ps','-axo','pid=,comm=,args='],text=True)
 hits=[l for l in text.splitlines() if re.search(r'^\s*\d+\s+\S*[Pp]ython\S*\s+',l) and any(x in l for x in ['train_segmentation','/trainer.py','/train_bounded.py'])]
 if hits:raise RuntimeError(hits)
def run(arm,seed):
 config_check()
 folder=P/f'{arm}_seed{seed}';folder.mkdir()
 def snapshot(step):
  q=folder/f'batch{step:04}.pt'
  torch.save(dict(model_state=model.state_dict(),optimizer=opt.state_dict(),seed=seed,batch=step,arm=arm,
                  rng=rng.bit_generator.state,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),
                  mps_rng=torch.mps.get_rng_state(),protocol=sha(gate/'PROTOCOL.md')),q)
  put(folder/f'batch{step:04}.json',dict(sha256=sha(q),bytes=q.stat().st_size))

 checkjobs()
 cfg=load_config(track(root/'src_eagle/configs/ct_seed0_full.json'));cfg['seed']=seed;setup(cfg)
 data=CTImages(cfg);ids=data.indices('train')
 store=np.load(track(root/cfg['paths']['features']),mmap_mode='r')
 cues=np.load(track(p/'cues.npy'));qids=read(track(p/'cue_summary.json'))['ids'];assert ids==qids
 nb=np.load(track(root/'src_eagle/runs/ct_seed0_training/train_neighbors.npy'))
 assert read(track(root/'src_eagle/runs/ct_seed0_training/neighbors.json'))['ordered_sample_ids']==[data.records[i]['sample_id'] for i in ids]
 ex=KeyExtractor(cfg,'mps');model=ResidualHead().to('mps').train()
 opt=torch.optim.Adam(model.parameters(),lr=cfg['eagle']['lr'])
 # Capture final-block output after trunk.norm for photometrically altered slices only.
 capt={};hook=ex.model.visual.trunk.norm.register_forward_hook(lambda module,args,out:capt.update(norm=out.detach()))
 objcfg=dict(cfg['eagle'],dim=768)
 # Setting global weight to zero isolates original local CE. Restore its configured .30 coefficient outside.
 if arm=='E1b':objcfg['global_loss_weight']=0.
 obj=ObjectNCE(SimpleNamespace(**objcfg),9).requires_grad_(False)
 corr=CorrespondenceLoss(SimpleNamespace(**cfg['eagle']))
 ab=root/'audit/eagle_t0/ablation.py';tree=ast.parse(track(ab).read_text())
 fn=next(x for x in tree.body if getattr(x,'name','')=='masked_nce')
 ns=dict(torch=torch,F=F);exec(compile(ast.Module([fn],[]),str(ab),'exec'),ns)
 rng=np.random.default_rng(seed);rows=[];snapshot(0)
 torch.mps.synchronize();start=time.monotonic()
 try:
  for b in range(500):
   selected=rng.choice(len(ids),16,replace=False);partner=np.array([nb[j,rng.integers(7)] for j in selected])
   ia=[ids[j] for j in selected];ip=[ids[j] for j in partner]
   for i in ia+ip:assert data.records[i]['split']=='train';track(Path(data.records[i]['image']))
   photos=[data.batch(ia),data.batch(ip),data.batch(ip,augment=True)]
   def frozen(sample,inds,aug):
    k=ex(sample)
    if aug:
     feat=capt['norm'][:,1:].transpose(1,2).reshape(-1,768,28,28)
     t=F.normalize(feat,dim=1)
    else:
     t=F.normalize(torch.from_numpy(np.array(store[inds])).reshape(-1,28,28,768).permute(0,3,1,2),dim=1).to('mps')
    return k,t
   pairs=[frozen(x,y,z) for x,y,z in zip(photos,[ia,ip,ip],[False,False,True])]
   f=[k for k,t in pairs];code=[model(t,k) for k,t in pairs]
   pos,_,neg,_=corr(*f,*code);loss=.1*(.25*pos+.63*neg.mean())
   if arm!='E1a':
    cue=torch.from_numpy(cues[partner].astype('int64')).to('mps');valid=cue!=9
    a,z=[v.permute(0,2,3,1).reshape(-1,768) for v in code[1:]]
    extra=ns['masked_nce'](obj,a,z,cue,f[1],valid)+ns['masked_nce'](obj,z,a,cue,f[2],valid)
    loss=loss+.85*extra*(.30 if arm=='E1b' else 1.)
   model.zero_grad(set_to_none=True);loss.backward()
   assert torch.isfinite(loss) and all(torch.isfinite(v.grad).all() for v in model.parameters())
   opt.step();torch.mps.synchronize()
   value=float(loss.detach());rows.append(value)
   with (folder/'train.jsonl').open('a') as fp:fp.write(json.dumps(dict(batch=b+1,loss=value,elapsed=time.monotonic()-start))+'\n')
   if b+1 in [100,200,300,500]:snapshot(b+1)
   if (b+1)%50==0:print(arm,seed,b+1,flush=True)
  assert len(rows)==500
  return dict(seconds=time.monotonic()-start,batches=len(rows),losses=rows,optimizer_steps=len(rows))
 finally:hook.remove();ex.close()
if __name__=='__main__':
 arm,seed=sys.argv[1:];seed=int(seed);assert arm in ['E1a','E1b','E1c'] and seed in [0,1]
 with labels_closed():out=run(arm,seed)
 folder=P/f'{arm}_seed{seed}';put(folder/'inputs.json',hashes);put(folder/'complete.json',out)
