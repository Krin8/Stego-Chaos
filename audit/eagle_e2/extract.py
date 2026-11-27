from common import *
seed=int(sys.argv[1]);folder=P/f'E1b_seed{seed}';cfg=config(seed);data=Images(cfg,ALL);ex=KeyExtractor(cfg,'mps');raw=Rows(A/'improve/B2_448_features.npy',ALL);models={};outputs={}
for b in [300,500]:
 q=folder/f'batch{b:04}.pt';verify(q,read(q.with_suffix('.json'))['sha256']);h=ResidualHead().to('mps').eval().requires_grad_(False);h.load_state_dict(torch.load(q,map_location='mps',weights_only=True)['model_state']);models[b]=h;outputs[b]=np.lib.format.open_memmap(folder/f'codes{b:04}.npy',mode='w+',dtype=np.float32,shape=(len(ALL),784,768))
start=time.monotonic()
with torch.inference_mode():
 for st in range(0,len(ALL),4):
  ids=ALL[st:st+4];k=ex(data.batch(ids));t=torch.cat([token(raw,i) for i in ids]).to('mps')
  for b,h in models.items():outputs[b][st:st+len(ids)]=h(t,k).cpu().permute(0,2,3,1).reshape(-1,784,768).numpy()
  if st%200==0:print('extract',seed,st,len(ALL),flush=True)
ex.close()
for b,v in outputs.items():
 v.flush();q=folder/f'codes{b:04}.npy';put(q.with_suffix('.json'),dict(sha256=sha(q),indices=ALL,seconds=time.monotonic()-start,labels=0))
