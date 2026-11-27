"""Gate EC2 Stage A only: fit12 K8/N3 and seal all thresholded F1 predictions; no labels."""
from runtime import *
from src2.preprocessing import crop_image, image_tensor
from src2.backbone import load_backbone
from src_eagle.backbone import KeyExtractor
from src_eagle.data import CTImages
from sklearn.cluster import KMeans
import sys, math, gc, struct, zlib
TAUS=[.50,.40,.30,.25,.20,.15,.10]
KMSEEDS=list(range(5))
STATES=['frozen_B12','shared_S_batch000']+[f'{a}_batch{s:03d}' for a in ['C0','C1','C2'] for s in [300,500]]
STAGE=O/'stageA'; UNITS=STAGE/'units'; CACHE=STAGE/'cache'
STAGE.mkdir(exist_ok=True);UNITS.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
# E2's exact sealed native-frame inverse crop, guided filter and morphology.
ns=dict(np=np,torch=torch,F=F,nd=ndi,Path=Path,struct=struct,zlib=zlib,track=track)
selected(P/'copied/e2_inherited.py',['image','inverse','guided','disk','finish'],ns)
image,inverse,guided,finish=[ns[n] for n in ['image','inverse','guided','finish']]

def dist(x,c):return np.maximum(0,(x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*x@c.T)
def token(rows,i):return F.normalize(torch.from_numpy(rows[int(i)]).reshape(1,28,28,768).permute(0,3,1,2),dim=1)
def write_json(path,obj):
 tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n');tmp.replace(path)
def verify_hash_sidecar(path):
 q=Path(path);want=q.with_suffix('.sha256').read_text().split()[0];got=sha(q);assert want==got,(q,want,got);return got
def check_time():
 start=datetime.datetime.fromisoformat(read(O/'stage1_start.json')['started_utc'])
 hours=(datetime.datetime.now(datetime.timezone.utc)-start).total_seconds()/3600
 if hours>14:raise TimeoutError(f'EC2 Stage 1 exceeded 14-hour cap ({hours:.2f}h)')

def checkpoint_for(state):
 if state=='shared_S_batch000':return O/'training/C0/seed0/checkpoints/snapshot_0000.pt'
 if state.startswith('C'):
  arm=state[:2];step=int(state.rsplit('batch',1)[1]);return O/f'training/{arm}/seed0/checkpoints/snapshot_{step:04d}.pt'
 return None

def input_state_hash(state):
 cp=checkpoint_for(state)
 if cp is None:return {'kind':'frozen_B12','feature_cache':str(A/'improve/B2_448_features.npy'),'checkpoint':None}
 track(cp)
 ck=verify_hash_sidecar(cp)
 return {'kind':state,'checkpoint':str(cp),'checkpoint_sha256':ck}

def make_code_cache(state,raw):
 """One active state cache, resumable only at fully flushed image batches."""
 cp=checkpoint_for(state);assert cp is not None
 codepath=CACHE/'codes_active.npy';metapath=CACHE/'codes_active.json';stateid=input_state_hash(state)
 lookup={int(i):j for j,i in enumerate(ALL)};shape=(len(ALL),784,768)
 if codepath.exists():
  meta=read(metapath);assert meta['state']==state and meta['checkpoint_sha256']==stateid['checkpoint_sha256']
  if meta.get('complete'):
   got=sha(codepath);assert got==meta['sha256'];return np.load(codepath,mmap_mode='r',allow_pickle=False),meta
  done=int(meta['rows_complete'])
  mm=np.lib.format.open_memmap(codepath,mode='r+',dtype=np.float32,shape=shape)
 else:
  mm=np.lib.format.open_memmap(codepath,mode='w+',dtype=np.float32,shape=shape);done=0
  meta=dict(state=state,checkpoint_sha256=stateid['checkpoint_sha256'],shape=shape,dtype='float32',rows_complete=0,complete=False,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
  write_json(metapath,meta)
 cfg=config(0);cfg['eagle']['dim']=768;cfg['eagle']['input_dim']=2304;cfg['eagle']['batches']=500
 net=Head().to('mps').eval();ckpt=torch.load(cp,map_location='cpu',weights_only=False)
 assert ckpt['arm']==('C0' if state=='shared_S_batch000' else state[:2]) and ckpt['seed']==0
 assert ckpt['protocol_sha']==sha(P/'PROTOCOL.md') and ckpt['addendum_sha']==sha(P/'DECLARED_ADDENDUM.md')
 net.load_state_dict(ckpt['model'],strict=True);del ckpt
 extractor=KeyExtractor(cfg,'mps')
 data=CTImages.__new__(CTImages);data.cfg=cfg;data.records={int(i):dict(REC[int(i)],image=str(O/'images'/Path(REC[int(i)]['image']).name)) for i in ALL}
 try:
  for st in range(done,len(ALL),8):
   check_time();ids=[int(x) for x in ALL[st:min(st+8,len(ALL))]]
   for i in ids:track(data.records[i]['image'])
   imgs=data.batch(ids,augment=False).to('mps')
   ts=torch.cat([token(raw,i) for i in ids]).to('mps')
   with torch.inference_mode():
    ks=extractor(imgs).to('mps');zz=net(ts,ks).permute(0,2,3,1).reshape(len(ids),784,768).float().cpu().numpy()
   mm[st:st+len(ids)]=zz;mm.flush();done=st+len(ids)
   meta.update(rows_complete=done,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write_json(metapath,meta)
   if done%128==0 or done==len(ALL):print('CODE_ROWS',state,done,len(ALL),flush=True)
  extractor.close();del extractor,net;torch.mps.empty_cache()
 except BaseException:
  try:extractor.close()
  except Exception:pass
  raise
 del mm
 meta.update(complete=True,sha256=sha(codepath),rows_complete=len(ALL),completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 write_json(metapath,meta);print('CODE_CACHE_SEALED',state,meta['sha256'],flush=True)
 return np.load(codepath,mmap_mode='r',allow_pickle=False),meta

def build_get(state,raw,codes=None):
 lookup={int(i):j for j,i in enumerate(ALL)}
 if state=='frozen_B12':
  return lambda i:F.normalize(torch.from_numpy(raw[int(i)]).reshape(1,28,28,768).permute(0,3,1,2),dim=1)[0].permute(1,2,0).reshape(784,768).numpy()
 return lambda i:np.asarray(codes[lookup[int(i)]],dtype=np.float32)

def naming_and_predictions(state,kmseed,get,raw,unit,attempt):
 started=time.monotonic();work=attempt/'kmeans_work.npy'
 x=np.lib.format.open_memmap(work,mode='w+',dtype=np.float32,shape=(len(FIT)*784,768))
 for j,i in enumerate(FIT):x[j*784:(j+1)*784]=get(int(i))
 x.flush();kstart=time.monotonic();km=KMeans(n_clusters=8,random_state=kmseed,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',copy_x=False).fit(x)
 fitsec=time.monotonic()-kstart;centers=km.cluster_centers_.astype(np.float32,copy=True);np.save(attempt/'centers.npy',centers);del x;work.unlink()
 geom=Rows(A/'naming/body_patch_geometry.npy',FIT);xy=Rows(A/'naming/patch_centres_xy.npy',FIT)
 totals=np.zeros((8,4),'d');nearest=[[] for _ in range(8)];gaps=[];usage=np.zeros(8,'int64');stdev=[];vmeans=[]
 for i in FIT:
  xx=get(int(i));d=dist(xx,centers);lab=d.argmin(1);g=geom[int(i)];bt=np.flatnonzero(g[:,0]>0);two=np.partition(d,1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0]);usage+=np.bincount(lab,minlength=8)
  stdev.append(float(xx.std(0,ddof=0).mean()));v=xx.mean(0);vmeans.append(v/max(1e-12,np.linalg.norm(v)))
  for c in range(8):
   choose=bt[lab[bt]==c];totals[c,0]+=len(choose);totals[c,1:]+=g[choose,1:4].astype('d').sum(0)
   order=np.argsort(d[bt,c],kind='stable')[:200];nearest[c]=sorted(nearest[c]+[(float(d[t,c]),int(i),int(t)) for t in bt[order]])[:200]
 temperature=max(1e-6,float(np.median(np.concatenate(gaps)))/float(np.log(4)));stats=[]
 for c in range(8):
  count=totals[c,0];xx,yy,hu=totals[c,1:]/count if count else [0,0,0]
  stats.append(dict(cluster=c,body_patches=int(count),area=float(count/max(1,totals[:,0].sum())),centroid_x=float(xx),centroid_y=float(yy),mean_HU=float(hu),candidate=bool(count and xx<.5 and yy<.6 and 40<=hu<=180)))
 cand=[r for r in stats if r['candidate']];n2=max(cand,key=lambda r:r['area'])['cluster'] if cand else None
 text=np.load(track(O/'text_embeddings.npy'),allow_pickle=False);cfg=config(0);cfg224=config(0);cfg224['preprocessing']=dict(cfg224['preprocessing'],resolution=224)
 net=load_backbone(cfg).to('mps').eval().requires_grad_(False);unique=sorted({(int(i),int(t)) for group in nearest for d,i,t in group});embeddings={};imgcache={};nstart=time.monotonic()
 with torch.inference_mode():
  for st in range(0,len(unique),16):
   keys=unique[st:st+16];batch=[]
   for i,t in keys:
    assert i in FIT
    if i not in imgcache:imgcache[i]=image(O/'images'/Path(REC[i]['image']).name)
    cx,cy=xy[i][t];box=[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112]
    batch.append(image_tensor(crop_image(imgcache[i],box),cfg224))
   e=net.encode_image(torch.stack(batch).to('mps'),normalize=True).cpu().numpy()
   for key,v in zip(keys,e):embeddings[key]=v
 del net;torch.mps.empty_cache()
 avg=np.stack([np.stack([embeddings[(i,t)] for d,i,t in group]).mean(0) for group in nearest]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12)
 assert all(nearest),('a cluster had no body patches available for N1',state,kmseed,[c for c,v in enumerate(nearest) if not v])
 sim=avg@text.T;sd=sim.std(0,keepdims=True);z=np.divide(sim-sim.mean(0,keepdims=True),sd,out=np.zeros_like(sim),where=sd>0);n1=int(z[:,0].argmax());n3=n1 if n1==n2 else None
 means=np.stack(vmeans);cos=float(((means.sum(0)**2).sum()-len(means))/(len(means)*(len(means)-1)));fr=usage/usage.sum()
 naming=dict(N1=n1,N2=n2,N3=n3,clusters=stats,cosine=sim.tolist(),z_scores=z.tolist(),temperature=temperature,fit_patients=split['fit_patients'],nearest=nearest)
 write_json(attempt/'naming.json',naming)
 fit_metrics=dict(code_std=float(np.mean(stdev)),cross_image_cosine=cos,cluster_usage=fr.tolist(),cluster_entropy=float(-(fr*np.log(np.maximum(fr,1e-12))).sum()),active_1percent=int((fr>=.01).sum()),kmeans_seconds=fitsec,kmeans_inertia=float(km.inertia_),kmeans_iterations=int(km.n_iter_),n1_image_crop_seconds=time.monotonic()-nstart,labels_opened=0)
 write_json(attempt/'fit_metrics.json',fit_metrics)
 out=np.empty((len(TAUS),len(ALL),6272),'B');take=np.arange(224)*512//224;predstart=time.monotonic()
 for j,i in enumerate(ALL):
  xx=get(int(i));dd=dist(xx,centers);w=np.exp(-(dd-dd.min(1,keepdims=True))/temperature);w/=w.sum(1,keepdims=True)
  field=w[:,n3].reshape(28,28) if n3 is not None else np.zeros((28,28),'f')
  im=image(O/'images'/Path(REC[int(i)]['image']).name);gf=guided(im,inverse(field,REC[int(i)]['box']))
  for k,tau in enumerate(TAUS):out[k,j]=np.packbits(finish(gf>=tau)[np.ix_(take,take)])
  if (j+1)%200==0:print('PRED',state,kmseed,j+1,len(ALL),flush=True)
 np.savez_compressed(attempt/'predictions.npz',masks=out)
 return dict(state=state,km_seed=kmseed,unit=str(unit),attempt=str(attempt),kmeans_seconds=fitsec,naming_and_embed_seconds=time.monotonic()-nstart,prediction_seconds=time.monotonic()-predstart,total_seconds=time.monotonic()-started,thresholds=TAUS,indices=ALL,fit_indices=FIT,heldout_indices=HELD,N1=n1,N2=n2,N3=n3,temperature=temperature,labels_opened=0)

def run_unit(state,kmseed,get,raw,code_meta=None):
 check_time();unit=UNITS/f'{state}_kmseed{kmseed}';unit.mkdir(exist_ok=True)
 sealed=unit/'sealed_unit.json'
 if sealed.exists():
  s=read(sealed);assert s['unit_sha256']==sha(unit/'attempts'/s['attempt_name']/'seal.json');assert s['label_opens']==0;print('UNIT_ALREADY_SEALED',state,kmseed,flush=True);return
 ad=unit/'attempts';ad.mkdir(exist_ok=True);nums=[int(p.name.split('_')[-1]) for p in ad.glob('attempt_*') if p.is_dir()];attempt=ad/f'attempt_{max(nums+[0])+1:03d}';attempt.mkdir()
 before_inputs=set(INPUTS);before_access=len(ACCESSES);meta=naming_and_predictions(state,kmseed,get,raw,unit,attempt)
 files={q.name:sha(q) for q in attempt.iterdir() if q.is_file()};
 seal=dict(**meta,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),state_input=input_state_hash(state),files=files,input_hashes={k:v for k,v in INPUTS.items()},code_cache_sha256=(code_meta.get('sha256') if code_meta else None),access_records=ACCESSES[before_access:],label_opens=0,protocol_sha=sha(P/'PROTOCOL.md'),addendum_sha=sha(P/'DECLARED_ADDENDUM.md'))
 write_json(attempt/'seal.json',seal);(attempt/'seal.sha256').write_text(sha(attempt/'seal.json')+'  seal.json\n')
 pointer=dict(attempt_name=attempt.name,unit_sha256=sha(attempt/'seal.json'),prediction_sha256=files['predictions.npz'],label_opens=0)
 write_json(sealed,pointer);(unit/'sealed_unit.sha256').write_text(sha(sealed)+'  sealed_unit.json\n')
 print('UNIT_SEALED',state,kmseed,pointer['unit_sha256'],flush=True)

def main():
 overlap();check_time();assert sha(P/'PROTOCOL.md')=='ac7862b6edcb337ff0b4bf40adb62a182ab06c14d16fb8a73167f5fd7e777de7';assert sha(P/'DECLARED_ADDENDUM.md')=='674390044b6e3d4abfd271d3616f05441af063b184604d1804f9bf2ccaee9ed3'
 # Confirm shared batch-zero checkpoint model tensors are identical across all three arm initializations.
 modelhashes=[]
 for arm in ['C0','C1','C2']:
  cp=O/f'training/{arm}/seed0/checkpoints/snapshot_0000.pt';verify_hash_sidecar(cp);st=torch.load(cp,map_location='cpu',weights_only=False)['model'];h=hashlib.sha256()
  for k,v in sorted(st.items()):h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
  modelhashes.append(h.hexdigest())
 assert len(set(modelhashes))==1,modelhashes
 write_json(STAGE/'shared_batch0_state_check.json',dict(model_hashes=modelhashes,identical=True))
 raw=Rows(A/'improve/B2_448_features.npy',ALL)
 # If a prior interruption occurred after all five readouts were sealed but before cache cleanup, free that completed transient cache.
 if (CACHE/'codes_active.json').exists():
  stale=read(CACHE/'codes_active.json')
  stale_state=stale['state'];all_done=all((UNITS/f'{stale_state}_kmseed{k}'/'sealed_unit.json').exists() for k in KMSEEDS)
  if all_done:
   assert stale.get('complete') and sha(CACHE/'codes_active.npy')==stale['sha256']
   (CACHE/'codes_active.npy').unlink();(CACHE/'codes_active.json').unlink()
 for state in STATES:
  # Skip a state only after all five unit seals verify.
  complete=True
  for ks in KMSEEDS:
   q=UNITS/f'{state}_kmseed{ks}'/'sealed_unit.json'
   if not q.exists():complete=False;break
   sv=read(q);attempt=q.parent/'attempts'/sv['attempt_name'];assert sha(attempt/'seal.json')==sv['unit_sha256'];assert sha(attempt/'predictions.npz')==sv['prediction_sha256']
  if complete:
   print('STATE_ALREADY_SEALED',state,flush=True);continue
  codes=None;code_meta=None
  if state!='frozen_B12':codes,code_meta=make_code_cache(state,raw)
  get=build_get(state,raw,codes)
  for ks in KMSEEDS:run_unit(state,ks,get,raw,code_meta)
  del codes;gc.collect()
  if state!='frozen_B12':
   meta=read(CACHE/'codes_active.json');assert meta['complete'];write_json(STAGE/f'{state}_code_cache_record.json',meta)
   (CACHE/'codes_active.npy').unlink();(CACHE/'codes_active.json').unlink()
  # State seal after its five independent k-means readout seals.
  units=[]
  for ks in KMSEEDS:
   q=UNITS/f'{state}_kmseed{ks}'/'sealed_unit.json';v=read(q);units.append(dict(kmeans_seed=ks,unit_sha256=v['unit_sha256'],prediction_sha256=v['prediction_sha256']))
  write_json(STAGE/f'{state}_state_seal.json',dict(state=state,units=units,complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),label_opens=0,protocol_sha=sha(P/'PROTOCOL.md'),addendum_sha=sha(P/'DECLARED_ADDENDUM.md')))
  print('STATE_SEALED',state,flush=True)
 # Do not write a global seal until all 40 prediction units verify.
 units=[]
 for state in STATES:
  for ks in KMSEEDS:
   q=UNITS/f'{state}_kmseed{ks}'/'sealed_unit.json';assert q.exists(),(state,ks)
   v=read(q);attempt=q.parent/'attempts'/v['attempt_name'];assert sha(attempt/'seal.json')==v['unit_sha256'];assert sha(attempt/'predictions.npz')==v['prediction_sha256']
   units.append(dict(state=state,kmeans_seed=ks,unit_sha256=v['unit_sha256'],prediction_sha256=v['prediction_sha256'],path=str(attempt.relative_to(O))))
 manifest=dict(stage='A',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),states=STATES,kmeans_seeds=KMSEEDS,thresholds=TAUS,units=units,total_units=len(units),label_opens=0,heldout_label_opens=0,protocol_sha=sha(P/'PROTOCOL.md'),addendum_sha=sha(P/'DECLARED_ADDENDUM.md'),input_hashes=INPUTS,access_records=ACCESSES)
 write_json(STAGE/'GLOBAL_STAGE_A_SEAL.json',manifest);(STAGE/'GLOBAL_STAGE_A_SEAL.sha256').write_text(sha(STAGE/'GLOBAL_STAGE_A_SEAL.json')+'  GLOBAL_STAGE_A_SEAL.json\n')
 print('GLOBAL_STAGE_A_SEALED',sha(STAGE/'GLOBAL_STAGE_A_SEAL.json'),len(units),flush=True)
if __name__=='__main__':main()
