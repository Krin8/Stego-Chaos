"""Exact E1b training copied into the new fit12-only experiment."""
from common import *
from types import SimpleNamespace
from src_eagle.reference import CorrespondenceLoss,ObjectNCE
masked_nce=function(P/'copied/ablation.py','masked_nce',dict(torch=torch,F=F))

def run(seed,timing=False):
 overlap();prep=read(PF/'prepare_seal.json');assert prep['passed'];verify(PF/'prepare_seal.json',(PF/'prepare_seal.sha256').read_text().split()[0])
 for name in ['cues.npy','prototypes.npy','panel_keys.npy','neighbors.npy']:verify(PF/name,prep['files'][name])
 if not timing:
  gate=read(PF/'timing_gate.json');assert gate['passed'] and gate['projected_total_hours']<=6
  launch=read(P/'launch.json')
  for name,h in launch['files'].items():verify(P/name,h)
 folder=P/('timing' if timing else f'E1b_seed{seed}');folder.mkdir(exist_ok=False)
 cfg=config(seed);setup(cfg);data=Images(cfg,FIT);raw=Rows(A/'improve/B2_448_features.npy',FIT)
 cues=np.load(PF/'cues.npy');nb=np.load(PF/'neighbors.npy')
 assert read(PF/'neighbors.json')['ordered_sample_ids']==[REC[i]['sample_id'] for i in FIT]
 ex=KeyExtractor(cfg,'mps');model=ResidualHead().to('mps').train();opt=None if timing else torch.optim.Adam(model.parameters(),lr=cfg['eagle']['lr'])
 orig=statehash(model);capt={};hook=ex.model.visual.trunk.norm.register_forward_hook(lambda module,args,out:capt.update(norm=out.detach()))
 obj=ObjectNCE(SimpleNamespace(**dict(cfg['eagle'],dim=768,global_loss_weight=0.)),9).requires_grad_(False)
 corr=CorrespondenceLoss(SimpleNamespace(**cfg['eagle']));rng=np.random.default_rng(seed)
 pk=torch.from_numpy(np.load(PF/'panel_keys.npy')).reshape(-1,28,28,2304).permute(0,3,1,2).to('mps');pt=torch.cat([token(raw,i) for i in PANEL]).to('mps')
 def monitor(step):
  model.eval()
  with torch.no_grad():
   z=model(pt,pk);std=z.flatten(2).std(2,unbiased=False).mean();v=F.normalize(z.mean((2,3)),dim=1);c=v@v.T;take=~torch.eye(len(v),dtype=torch.bool,device='mps')
   row=dict(batch=step,code_std=float(std.cpu()),cross_image_cosine=float(c[take].mean().cpu()),indices=PANEL,cluster_usage='computed at checkpoints by secondary fitted K8; no online cluster probe')
  with (folder/'monitors.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  model.train();return row
 def snapshot(step):
  q=folder/f'batch{step:04}.pt';torch.save(dict(model_state=model.state_dict(),optimizer=opt.state_dict(),seed=seed,batch=step,arm='E1b*',rng=rng.bit_generator.state,python_rng=random.getstate(),torch_rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state(),protocol=sha(P/'PROTOCOL.md'),fit_patients=FITPAT),q);put(q.with_suffix('.json'),dict(sha256=sha(q),bytes=q.stat().st_size))
 if not timing:snapshot(0);monitor(0)
 torch.mps.synchronize();start=time.monotonic()
 try:
  for b in range(20 if timing else 500):
   selected=rng.choice(len(FIT),16,replace=False);partner=np.array([nb[j,rng.integers(7)] for j in selected]);ia=[FIT[j] for j in selected];ip=[FIT[j] for j in partner]
   photos=[data.batch(ia),data.batch(ip),data.batch(ip,augment=True)]
   def frozen(sample,inds,aug):
    k=ex(sample)
    if aug:t=F.normalize(capt['norm'][:,1:].transpose(1,2).reshape(-1,768,28,28),dim=1)
    else:t=F.normalize(torch.from_numpy(raw[inds]).reshape(-1,28,28,768).permute(0,3,1,2),dim=1).to('mps')
    return k,t
   pairs=[frozen(x,y,z) for x,y,z in zip(photos,[ia,ip,ip],[False,False,True])];features=[k for k,t in pairs];code=[model(t,k) for k,t in pairs]
   pos,_,neg,_=corr(*features,*code);corr_loss=.1*(.25*pos+.63*neg.mean())
   cue=torch.from_numpy(cues[partner].astype('int64')).to('mps');valid=cue!=9
   a,z=[v.permute(0,2,3,1).reshape(-1,768) for v in code[1:]]
   extra=masked_nce(obj,a,z,cue,features[1],valid)+masked_nce(obj,z,a,cue,features[2],valid)
   loss=corr_loss+.85*.30*extra
   model.zero_grad(set_to_none=True);loss.backward()
   assert torch.isfinite(loss) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
   if opt:opt.step()
   torch.mps.synchronize()
   row=dict(batch=b+1,loss=float(loss.detach()),correspondence=float(corr_loss.detach()),object_nce_weighted=float((.85*.30*extra).detach()),seconds=time.monotonic()-start)
   with (folder/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   if not timing and (b+1)%50==0:print('monitor',seed,monitor(b+1),flush=True)
   if not timing and b+1 in [300,500]:snapshot(b+1)
   if timing:print('timing',b+1,row['seconds'],flush=True)
  if timing:assert statehash(model)==orig
  put(folder/'complete.json',dict(seconds=time.monotonic()-start,batches=b+1,optimizer_steps=0 if timing else b+1,seed=seed,labels=0,fit_patients=FITPAT))
 finally:hook.remove();ex.close()
if __name__=='__main__':run(int(sys.argv[1]),'--timing' in sys.argv)
