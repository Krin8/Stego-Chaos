from train_stage1 import *

def one(arm):
 cfg,data,raw,neighbors,extractor,hook,capt,model,opt,rng,obj,corr,pt,pk=load_initial(0)
 model.train();before=statehash(model)
 ids=[FIT[0],FIT[1]];partners=[int(neighbors[0,0]),int(neighbors[1,0])];pids=[FIT[x] for x in partners]
 ims=[data.batch(ids),data.batch(pids),data.batch(pids,augment=True)];pairs=[]
 for batch,idx,aug in zip(ims,[ids,pids,pids],[False,False,True]):
  keys=extractor(batch)
  if aug: tokens=F.normalize(capt['norm'][:,1:].transpose(1,2).reshape(-1,768,28,28),dim=1)
  else: tokens=F.normalize(torch.from_numpy(raw[idx]).reshape(-1,28,28,768).permute(0,3,1,2),dim=1).to('mps')
  pairs.append((keys.to('mps'),tokens.to('mps')))
 features=[model.dropout(k) for k,t in pairs];codes=[model(t,k) for k,t in pairs]
 pos,_,neg,_=corr(*features,*codes);lc=.25*pos+.63*neg.mean();ln=lc.new_zeros(())
 if arm!='C0':
  which='E0' if arm=='C1' else 'E2';sigma=read(A/'eagle_gate0/calibration.json')['sigma_rgb'];prep=config(0)['preprocessing'];directions=[]
  zs=[model.projected(x) for x in codes]
  for v in [1,2]:
   vals=[]
   for r in range(2):
    ss=codes[v][r].detach().permute(1,2,0).reshape(784,768).cpu().numpy();ii=ims[v][r].detach().cpu().numpy();g=construct(ss,ii,prep,sigma,which)[which]
    cue=torch.from_numpy(g['grid'].reshape(-1).astype('int64'))[None].to('mps');body=torch.from_numpy(g['body'].astype(bool))[None].to('mps') if which=='E2' else torch.ones((1,784),dtype=torch.bool,device='mps')
    vals.append(masked_nce(obj,zs[v][r*784:(r+1)*784],zs[3-v][r*784:(r+1)*784],cue,features[v][r:r+1],body))
   directions.append(torch.stack(vals).mean())
  ln=.85*(directions[0]+directions[1])
 lam=.9/200 if arm!='C0' else 0.;loss=(1-lam)*lc+lam*ln
 model.zero_grad(set_to_none=True);loss.backward()
 assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for n,p in model.named_parameters() if not (arm=='C0' and n.startswith('project.')))
 assert all(p.grad is None for p in extractor.model.parameters())
 model.zero_grad(set_to_none=True);assert before==statehash(model)
 mon=monitor(model,pt,pk,corr,pk,pt,0)
 out=dict(arm=arm,loss=float(loss.detach().cpu()),corr=float(lc.detach().cpu()),objnce=float(ln.detach().cpu()),monitor=mon,optimizer_steps=0,labels=0,weights_unchanged=True)
 print(json.dumps(out),flush=True)
 hook.remove();extractor.close()

for arm in ['C0','C1','C2']: one(arm)
