"""EC2 seed-0 trainer; only fit12 image rows; labels are blocked by runtime.guard."""
from runtime import *
from src2.preprocessing import load_image,crop_image,image_tensor
from torchvision.transforms import functional as TF
from sklearn.metrics import roc_auc_score
from src_eagle.reference import _ns
from src_eagle.reference import CorrespondenceLoss,ObjectNCE

ARMS=['C0','C1','C2'];TAUS=[.50,.40,.30,.25,.20,.15,.10]
def token(rows,i):
 return F.normalize(torch.from_numpy(rows[int(i)]).reshape(28,28,768).permute(2,0,1)[None],dim=1)

def check_time():
 q=O/'stage1_start.json'
 if not q.exists():return
 start=datetime.datetime.fromisoformat(json.loads(q.read_text())['started_utc'])
 hours=(datetime.datetime.now(datetime.timezone.utc)-start).total_seconds()/3600
 if hours>14:raise TimeoutError(f'EC2 Stage1 exceeded its 14-hour wall clock cap ({hours:.2f}h)')

def statehash(m):return [hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for v in m.state_dict().values()]

def save_ckpt(path,model,opt,rng,step,arm,attempt):
 d=dict(model=model.state_dict(),optimizer=opt.state_dict(),numpy_rng=rng.bit_generator.state,
        python_rng=random.getstate(),torch_rng=torch.get_rng_state(),mps_rng=torch.mps.get_rng_state(),
        step=step,seed=0,arm=arm,attempt=attempt,protocol_sha=sha(P/'PROTOCOL.md'),
        addendum_sha=sha(P/'DECLARED_ADDENDUM.md'),fit_patients=split['fit_patients'])
 tmp=path.with_suffix('.tmp');torch.save(d,tmp);tmp.replace(path);digest=sha(path)
 path.with_suffix('.sha256').write_text(digest+'  '+path.name+'\n')
 return digest

def monitor_auc(corr,f1,f2,c1,c2):
 """No-label ROC: loss-centered feature affinity predicts its above-shift indicator."""
 capture={};orig=_ns['tensor_correlation']
 def spy(a,b):
  v=orig(a,b)
  if 'fd' not in capture:capture['fd']=v.detach().cpu().clone()
  return v
 _ns['tensor_correlation']=spy
 try:_,cd=corr.helper(f1.cpu(),f2.cpu(),c1.cpu(),c2.cpu(),True)
 finally:_ns['tensor_correlation']=orig
 fd=capture['fd'];cd=cd.detach().cpu();old=fd.mean();fd=fd-fd.mean((3,4),keepdim=True);fd=fd-fd.mean()+old
 shift=(fd.mean()-cd.mean()).abs();target=(fd>shift).numpy().ravel();score=cd.clamp(0,.8).numpy().ravel()
 return float(roc_auc_score(target,score)) if target.any() and (~target).any() else None

def monitor(model,pt,pk,corr,raw_keys,random_tokens,step):
 model.eval()
 with torch.inference_mode():
  z=model(pt,pk)
  std=float(z.flatten(2).std(2,unbiased=False).mean().cpu())
  v=F.normalize(z.mean((2,3)),dim=1);mat=v@v.T;off=~torch.eye(len(v),dtype=torch.bool,device=v.device)
  cosine=float(mat[off].mean().cpu())
  # fixed panel random-image pairs; fixed 11x11 sample coords and no labels.
  # Fixed cyclic derangement: every pair is cross-image, with no label access.
  perm=np.roll(np.arange(len(pk)),1)
  f1=raw_keys;f2=raw_keys[perm]
  c1=z;c2=z[perm]
  gen=torch.Generator(device='cpu');gen.manual_seed(20261107+step);co=torch.rand((len(pk),11,11,2),device='cpu',generator=gen)*2-1
  a=_ns['sample'](f1.cpu(),co);b=_ns['sample'](f2.cpu(),co)
  ca=_ns['sample'](c1.cpu(),co);cb=_ns['sample'](c2.cpu(),co)
  auc=monitor_auc(corr,a,b,ca,cb)
 model.train();return dict(batch=step,code_std=std,cross_image_cosine=cosine,random_auc=auc,auc_label_definition='feature centered affinity > dynamic positive shift; no anatomy labels')

def load_initial(seed):
 cfg=config(seed);cfg['eagle']['dim']=768;cfg['eagle']['input_dim']=2304;cfg['eagle']['batches']=500
 setup(cfg);data=Images(cfg);raw=Rows(A/'improve/B2_448_features.npy',ALL);neighbors=np.load(track(O/'neighbors.npy'),allow_pickle=False)
 assert neighbors.shape==(len(FIT),30);assert read(O/'neighbors.json')['ordered_sample_ids']==[REC[i]['sample_id'] for i in FIT]
 extractor=KeyExtractor(cfg,'mps');capt={};hook=extractor.model.visual.trunk.norm.register_forward_hook(lambda m,a,out:capt.update(norm=out.detach()))
 model=Head().to('mps');opt=torch.optim.Adam(model.parameters(),lr=.0005);rng=np.random.default_rng(seed)
 obj=ObjectNCE(SimpleNamespace(**dict(cfg['eagle'],dim=768)),8).requires_grad_(False)
 corr=CorrespondenceLoss(SimpleNamespace(**cfg['eagle']))
 # Fixed 8 image monitor panel: extract only fit patients.
 panel=PANEL;assert len(panel)==8 and all(i in FIT for i in panel)
 pt=torch.cat([token(raw,i) for i in panel]).to('mps');pk=extractor(data.batch(panel)).to('mps')
 return cfg,data,raw,neighbors,extractor,hook,capt,model,opt,rng,obj,corr,pt,pk

def make_code(t,k,model):return model(t,k)

def compute_cues(model,pt,pk,arm,images):
 model.eval();rows=[];sigma=read(A/'eagle_gate0/calibration.json')['sigma_rgb'];prep=config(0)['preprocessing']
 with torch.inference_mode():
  for i,t,k in zip(PANEL,pt,pk):
   s=model(t[None],k[None])[0].detach().cpu().permute(1,2,0).reshape(784,768).numpy();im=images[i]
   selected='E2' if arm=='C2' else 'E0'
   d=construct(s,im,prep,sigma,selected)[selected]['grid'];rows.append(d)
 model.train();return np.stack(rows)

def train_arm(arm):
 assert arm in ARMS
 overlap();folder=O/'training'/arm/'seed0';(folder/'checkpoints').mkdir(parents=True,exist_ok=True);(folder/'attempts').mkdir(exist_ok=True)
 cfg,data,raw,neighbors,extractor,hook,capt,model,opt,rng,obj,corr,pt,pk=load_initial(0)
 ckdir=folder/'checkpoints';allck=sorted(ckdir.glob('recovery_*.pt'))
 if allck:
  ck=allck[-1];want=ck.with_suffix('.sha256').read_text().split()[0];assert sha(ck)==want
  state=torch.load(ck,map_location='cpu',weights_only=False);assert state['arm']==arm and state['seed']==0 and state['protocol_sha']==sha(P/'PROTOCOL.md') and state['addendum_sha']==sha(P/'DECLARED_ADDENDUM.md')
  model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);rng.bit_generator.state=state['numpy_rng'];random.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng']);torch.mps.set_rng_state(state['mps_rng']);start_step=state['step'];attempt=max([int(q.name.split('_')[1]) for q in (folder/'attempts').glob('attempt_*') if q.is_dir()] or [0])+1
 else:
  start_step=0;attempt=max([int(q.name.split('_')[1]) for q in (folder/'attempts').glob('attempt_*') if q.is_dir()] or [0])+1
  if not (O/'stage1_start.json').exists():put('stage1_start.json',dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha=sha(P/'PROTOCOL.md'),addendum_sha=sha(P/'DECLARED_ADDENDUM.md')))
  save_ckpt(ckdir/'snapshot_0000.pt',model,opt,rng,0,arm,attempt)
  init_res=[]
  with torch.no_grad():
   for t,k in zip(pt,pk):
    rr=model.residual(k[None]);s=model(t[None],k[None]);init_res.append(dict(residual=float(rr.abs().max().cpu()),delta=float((s-t[None]).abs().max().cpu())))
  if any(v['residual']!=0 or v['delta']>1e-6 for v in init_res):raise RuntimeError('Initialization gate failed before optimizer')
  put(folder.relative_to(O)/'init_gate.json',dict(rows=init_res,passed=True,labels=0,optimizer_steps=0))
 attempt_dir=folder/'attempts'/f'attempt_{attempt:03d}';attempt_dir.mkdir(exist_ok=False)
 log=(attempt_dir/'train.jsonl').open('x',buffering=1);codes=[];images={i:data.batch([i])[0].detach().cpu().numpy() for i in PANEL}
 panelkeys=pk.detach();panelt=pt.detach();codes.append(monitor(model,panelt,panelkeys,corr,panelkeys,pt,start_step))
 if start_step==0 and not (ckdir/'snapshot_0000.pt').exists():save_ckpt(ckdir/'snapshot_0000.pt',model,opt,rng,0,arm,attempt)
 # Restore dropout training mode after initialization monitor.
 # Recreate a missing sealed cue snapshot when resuming from its official checkpoint.
 if start_step in [300,500] and not (folder/f'cue_snapshot_{start_step:04d}.npy').exists():
  model.eval();grids=[];sigma=read(A/'eagle_gate0/calibration.json')['sigma_rgb'];prep=cfg['preprocessing']
  with torch.inference_mode():
   for i,t,k in zip(PANEL,pt,pk):
    ss=model(t[None],k[None])[0].permute(1,2,0).reshape(784,768).cpu().numpy();which='E2' if arm=='C2' else 'E0';grids.append(construct(ss,images[i],prep,sigma,which)[which]['grid'])
  grid=np.stack(grids);np.save(folder/f'cue_snapshot_{start_step:04d}.npy',grid);put(folder/f'cue_snapshot_{start_step:04d}.json',dict(sha256=sha(folder/f'cue_snapshot_{start_step:04d}.npy'),panel=PANEL,arm=arm,batch=start_step,labels=0,resumed_from_sealed_checkpoint=True))
 model.train();torch.mps.synchronize();started=time.monotonic()
 try:
  for b in range(start_step,500):
   check_time();j=rng.choice(len(FIT),16,replace=False);partner=np.array([neighbors[x,rng.integers(7)] for x in j]);ia=[FIT[x] for x in j];ip=[FIT[x] for x in partner]
   ims=[data.batch(ia),data.batch(ip),data.batch(ip,augment=True)];pairs=[]
   for batch,idx,aug in zip(ims,[ia,ip,ip],[False,False,True]):
    keys=extractor(batch)
    if aug:
     ft=capt['norm'][:,1:].transpose(1,2).reshape(-1,768,28,28);tokens=F.normalize(ft,dim=1)
    else:tokens=F.normalize(torch.from_numpy(raw[idx]).reshape(-1,28,28,768).permute(0,3,1,2),dim=1).to('mps')
    keys=keys.to('mps');tokens=tokens.to('mps');pairs.append((keys,tokens))
   features=[model.dropout(k) for k,t in pairs];codes3=[model(t,k) for k,t in pairs]
   pos,_,neg,_=corr(*features,*codes3);lc=.25*pos+.63*neg.mean();ln=lc.new_zeros(())
   if arm!='C0':
    which='E0' if arm=='C1' else 'E2';lossdirs=[];sigma=read(A/'eagle_gate0/calibration.json')['sigma_rgb'];prep=config(0)['preprocessing']
    for view in [1,2]:
     source,target=codes3[view],codes3[2 if view==1 else 1];z1=model.projected(source);z2=model.projected(target);imgs=ims[view]
     vals=[]
     for r in range(16):
      s=source[r].detach().permute(1,2,0).reshape(784,768).cpu().numpy();im=imgs[r].detach().cpu().numpy()
      graph=construct(s,im,prep,sigma,which)[which];cue=torch.from_numpy(graph['grid'].reshape(-1).astype('int64'))[None].to('mps');body=torch.from_numpy(graph['body'].astype(bool))[None].to('mps') if which=='E2' else torch.ones((1,784),dtype=torch.bool,device='mps')
      z1i=z1[r*784:(r+1)*784];z2i=z2[r*784:(r+1)*784];key=features[view][r:r+1]
      vals.append(masked_nce(obj,z1i,z2i,cue,key,body))
     lossdirs.append(torch.stack(vals).mean())
    ln=.85*(lossdirs[0]+lossdirs[1])
   lam=min(.9*(b+1)/200,.9) if arm!='C0' else 0.;loss=(1-lam)*lc+lam*ln
   model.zero_grad(set_to_none=True);loss.backward()
   if not torch.isfinite(loss):raise RuntimeError(f'Non-finite loss at {b+1}')
   for n,p in model.named_parameters():
    if n.startswith('project.') and arm=='C0':continue
    if p.grad is None or not torch.isfinite(p.grad).all():raise RuntimeError(f'Bad gradient {n} at {b+1}')
   if any(p.grad is not None for p in extractor.model.parameters()):raise RuntimeError('Backbone got gradients')
   opt.step();step=b+1
   log.write(json.dumps(dict(batch=step,loss=float(loss.detach().cpu()),corr=float(lc.detach().cpu()),objnce=float(ln.detach().cpu()),lambda_nce=lam,arm=arm,seed=0,seconds=time.monotonic()-started))+'\n')
   if step%50==0:
    row=monitor(model,panelt,panelkeys,corr,panelkeys,pt,step);log.write(json.dumps(row)+'\n');print(arm,row,flush=True)
    if step in [300,500]:
     save_ckpt(ckdir/f'snapshot_{step:04d}.pt',model,opt,rng,step,arm,attempt)
    save_ckpt(ckdir/f'recovery_{step:04d}.pt',model,opt,rng,step,arm,attempt)
    state={'arm':arm,'seed':0,'last_recovery_batch':step,'attempt':attempt,'protocol_sha':sha(P/'PROTOCOL.md'),'addendum_sha':sha(P/'DECLARED_ADDENDUM.md'),'checkpoint_sha':sha(ckdir/f'recovery_{step:04d}.pt')}
    put(folder.relative_to(O)/'training_state.json',state)
    if step in [300,500]:
     # Eval-mode cues for fixed panel, independently generated from current S.
     model.eval();grids=[];sigma=read(A/'eagle_gate0/calibration.json')['sigma_rgb'];prep=config(0)['preprocessing']
     with torch.inference_mode():
      for i,t,k in zip(PANEL,pt,pk):
       s=model(t[None],k[None])[0].permute(1,2,0).reshape(784,768).cpu().numpy();which='E2' if arm=='C2' else 'E0';grids.append(construct(s,images[i],prep,sigma,which)[which]['grid'])
     grid=np.stack(grids);np.save(folder/f'cue_snapshot_{step:04d}.npy',grid);put(folder/f'cue_snapshot_{step:04d}.json',dict(sha256=sha(folder/f'cue_snapshot_{step:04d}.npy'),panel=PANEL,arm=arm,batch=step,labels=0))
     model.train()
   check_time()
  log.close()
  put(folder.relative_to(O)/'complete.json',dict(arm=arm,seed=0,batches=500,last_recovery=500,seconds=time.monotonic()-started,labels_opened=0,optimizer_steps=500))
 finally:
  log.close();hook.remove();extractor.close()
if __name__=='__main__':train_arm(sys.argv[1])
