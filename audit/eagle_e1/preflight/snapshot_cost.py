"""Time a realistic batch-4 snapshot encoding pilot; gradients off."""
from benchmark import *
torch.set_num_threads(2);checkjobs()
with labels_closed(),torch.inference_mode():
 cfg=load_config(track(root/'src_eagle/configs/ct_seed0_full.json'));setup(cfg)
 data=CTImages(cfg);ids=data.indices('train');subset=[ids[j] for j in np.linspace(0,len(ids)-1,64,dtype=int)]
 arr=np.load(track(root/cfg['paths']['features']),mmap_mode='r')
 ex=KeyExtractor(cfg,'mps');model=ResidualHead().to('mps').eval()
 torch.mps.synchronize();start=time.monotonic()
 for n in range(0,len(subset),4):
  ix=subset[n:n+4]
  for i in ix:assert data.records[i]['split']=='train';track(Path(data.records[i]['image']))
  k=ex(data.batch(ix));t=F.normalize(torch.from_numpy(np.array(arr[ix])).reshape(-1,28,28,768).permute(0,3,1,2),dim=1).to('mps')
  o=model(t,k).cpu();assert torch.isfinite(o).all()
 torch.mps.synchronize();dt=time.monotonic()-start;ex.close()
 (p/'snapshot_cost.json').write_text(json.dumps(dict(slices=subset,seconds=dt,projected_encode_train16_seconds=len(ids)*dt/len(subset),inputs=hashes,steps=0),indent=1))
