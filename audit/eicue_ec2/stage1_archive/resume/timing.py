"""Twenty complete forward/backward batches per arm; no optimizer steps."""
from runtime import *
def main(arm):
 assert arm in ['C0','C1','C2'];overlap();cfg=config(0);setup(cfg)
 folder=O/('timing_'+arm);folder.mkdir(exist_ok=False)
 images=Images(cfg);raw=Rows(A/'improve/B2_448_features.npy',FIT);nb=np.load(track(O/'neighbors.npy'))
 ex=KeyExtractor(cfg,'mps');capt={};hook=ex.model.visual.trunk.norm.register_forward_hook(lambda m,a,o:capt.update(norm=o.detach()))
 head=Head().to('mps').train();initial=statehash(head)
 corr=CorrespondenceLoss(SimpleNamespace(**cfg['eagle']))
 obj=ObjectNCE(SimpleNamespace(**dict(cfg['eagle'],dim=768)),8).requires_grad_(False)
 rng=np.random.default_rng(0);sigma=read(A/'eagle_gate0/calibration.json')['sigma_rgb'];rows=[]
 torch.mps.synchronize();start=time.monotonic()
 try:
  for b in range(20):
   t0=time.monotonic();sel=rng.choice(len(FIT),16,replace=False);partner=[int(nb[j,rng.integers(7)]) for j in sel]
   ia=[FIT[j] for j in sel];ip=[FIT[j] for j in partner]
   photos=[images.batch(ia),images.batch(ip),images.batch(ip,augment=True)];pairs=[]
   for im,inds,aug in zip(photos,[ia,ip,ip],[False,False,True]):
    k=ex(im)
    t=F.normalize(capt['norm'][:,1:].transpose(1,2).reshape(-1,768,28,28),dim=1) if aug else F.normalize(torch.from_numpy(raw[inds]).reshape(-1,28,28,768).permute(0,3,1,2),dim=1).to('mps')
    pairs.append((k,t))
   codes=[head(t,k) for k,t in pairs];features=[head.dropout(k) for k,t in pairs]
   pos,_,neg,_=corr(*features,*codes);lc=.25*pos+.63*neg.mean();ln=lc.new_zeros(())
   graph_seconds=0.;cue_shapes=[]
   if arm!='C0':
    zp,za=[head.projected(s) for s in codes[1:]];perimage=[];which='E0' if arm=='C1' else 'E2'
    for source,target,ph,cd,key in [(zp,za,photos[1],codes[1],features[1]),(za,zp,photos[2],codes[2],features[2])]:
     values=[]
     for j in range(16):
      t1=time.monotonic();f=cd[j].detach().permute(1,2,0).reshape(784,768).cpu().numpy();im=ph[j].numpy()
      graph=construct(f,im,cfg['preprocessing'],sigma,which)[which];graph_seconds+=time.monotonic()-t1
      cue=torch.from_numpy(graph['grid'].astype('int64'))[None].to('mps');valid=cue!=8
      values.append(masked_nce(obj,source[j],target[j],cue,key[j:j+1],valid));cue_shapes.append(dict(k=graph['k'],body=int(valid.sum().cpu())))
     perimage.append(torch.stack(values).mean())
    ln=.85*(perimage[0]+perimage[1])
   lam=min(.9*(b+1)/200,.9) if arm!='C0' else 0.
   loss=(1-lam)*lc+lam*ln;head.zero_grad(set_to_none=True);loss.backward()
   assert torch.isfinite(loss)
   grads=[p.grad for n,p in head.named_parameters() if not (arm=='C0' and n.startswith('project.'))]
   assert all(g is not None and torch.isfinite(g).all() for g in grads)
   assert all(p.grad is None for p in ex.model.parameters())
   torch.mps.synchronize();row=dict(batch=b+1,seconds=time.monotonic()-t0,elapsed=time.monotonic()-start,graph_seconds=graph_seconds,loss=float(loss.detach().cpu()),corr=float(lc.detach().cpu()),nce=float(ln.detach().cpu()),lambda_nce=lam,optimizer_steps=0)
   rows.append(row)
   with (folder/'batches.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
   print(arm,b+1,'seconds',round(row['seconds'],3),'total',round(row['elapsed'],2),flush=True)
  assert statehash(head)==initial
  put(folder.relative_to(O)/'complete.json',dict(arm=arm,batches=20,seconds=time.monotonic()-start,rows=rows,state_unchanged=True,optimizer_steps=0,labels_opened=0))
 finally:hook.remove();ex.close()
if __name__=='__main__':main(sys.argv[1])
