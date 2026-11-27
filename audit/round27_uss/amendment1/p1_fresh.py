from common import *
import numpy as np,torch,random
from types import SimpleNamespace
from src2 import utils
from src2.modules import StegoHead,objective
from src2.loss import ColocatedCorrelationLoss,adjacent_partners
from src2.collapse_monitor import measure
from src2.state import capture
from threadpoolctl import threadpool_limits
import torch.nn.functional as F
def train(f):
 gate(f'P1 train {f}');dest=scratch/'P1'/f'fold{f}';dest.mkdir(parents=True,exist_ok=True)
 ck=dest/'final.pt';rec=dest/'receipt.json'
 if rec.exists():check(ck,read(rec)['sha256']);return
 cfg=utils.load_config(root/'src2/configs/train_config.yaml');utils.setup(cfg)
 cfg_ns=SimpleNamespace(**cfg['training']);rows=[];geometry=[]; arrays={}
 train_cases=sorted(set(cases)-set(folds[str(f)]))
 from audit.round24 import train as base
 for c in train_cases:
  meta,arr=base.load_case('W',c);arrays[c]=arr
  for row,z in enumerate(meta['z_indices']):
   rows.append((c,row));geometry.append(dict(patient_id=c,series_uid=c,physical_position=z))
 def batch(ii):
  parts=[np.asarray(arrays[rows[i][0]][rows[i][1]],np.float32) for i in ii]
  return F.normalize(torch.from_numpy(np.stack(parts)).reshape(-1,28,28,768).permute(0,3,1,2).contiguous(),dim=1)
 # Reapply the original P1 seed/thread settings after importing the AMOS input adapter.
 utils.setup(cfg);net=StegoHead(clean_teacher=False);optim=torch.optim.Adam(net.parameters(),lr=cfg_ns.lr)
 crit=ColocatedCorrelationLoss(cfg_ns,torch.ones(16,dtype=torch.bool))
 rng=np.random.default_rng(0);mrng=np.random.default_rng(cfg_ns.monitor_seed)
 mon=[int(mrng.choice([i for i,(cc,row) in enumerate(rows) if cc==c])) for c in train_cases]
 pos,valid,_=adjacent_partners(geometry,mon,mrng);fixed=(batch(mon),batch(pos));val=torch.tensor(valid);measure(net,crit,cfg_ns,fixed,val)
 order=rng.permutation(len(rows));cursor=0;bad=0;start=time.monotonic()
 with (dest/'loss.jsonl').open('w') as log:
  for step in range(1,501):
   gate(f'P1 {f} batch{step}')
   if cursor+16>len(order):order=rng.permutation(len(rows));cursor=0
   ids=order[cursor:cursor+16];cursor+=16;pos,valid,_=adjacent_partners(geometry,ids,rng);crit.valid=torch.tensor(valid)
   net.train();ta,za=net(batch(ids));tb,zb=net(batch(pos));loss,terms=objective(crit,cfg_ns,ta,tb,za,zb)
   assert torch.isfinite(loss);optim.zero_grad(set_to_none=True);loss.backward();optim.step()
   e=dict(step=step,loss=float(loss.detach()))
   if step%50==0:
    e['monitor']=measure(net,crit,cfg_ns,fixed,val);bad=bad+1 if not e['monitor']['healthy'] else 0
   print(json.dumps(e),file=log,flush=True)
 torch.save(capture(net,optim,rng,order,cursor,500,bad),ck)
 save(rec,dict(fold=f,seed=0,updates=500,train_cases=train_cases,heldout_cases=folds[str(f)],labels_opened=0,sha256=sha(ck),seconds=time.monotonic()-start))
if __name__=='__main__':
 validated()
 with threadpool_limits(limits=4):
  for f in range(5):train(f)
