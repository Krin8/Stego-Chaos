from common import *
from src2.clustering import distances,fields
from src2.preprocessing import load_image,inverse_grid
from src2.postprocessing import guided,largest
from src2.naming import select
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import argparse,time
p=argparse.ArgumentParser();p.add_argument('--readout',required=True);p.add_argument('--output',required=True);args=p.parse_args();record_command();verify_protocol()
name=args.readout
if name=='frozen':arm=None;seed=0;mode='frozen'
else:
 arm=name[0];seed=int(name[1]);mode=name[3:];assert arm in ('C','A') and mode in ('raw','nl_L2','full_L2')
with labels_closed(),torch.no_grad(),threadpool_limits(limits=2):
 cfg=config(seed);s=FitStore(cfg);fit=s.indices('train');ids=[i for i,r in enumerate(s.records) if r['split']=='train'];fitset=set(fit)
 assert not {s.records[i]['patient'] for i in ids}&EXCLUDED
 geometry=ROOT/'audit/naming/body_patch_geometry.npy';gm=json.loads((ROOT/'audit/naming/stageA_manifest.json').read_text());assert sha256(geometry)==gm['output_sha256'][geometry.name];geom=np.load(geometry,mmap_mode='r')
 m=None;checkpoint=None
 if arm:
  run=HERE/f'{arm}{seed}';done=json.loads((run/'complete.json').read_text());assert done['batches']==500 and not done['stopped']
  checkpoint=sha256(run/'final.pt');assert checkpoint==done['checkpoint_sha256'];st=torch.load(run/'final.pt',weights_only=True,map_location='cpu');m=Head(arm).eval().requires_grad_(False);m.load_state_dict(st['state_dict'],strict=True)
 dest=HERE/args.output;dest.mkdir(exist_ok=False);pd=dest/'predictions';pd.mkdir();width=768 if m is None else 70
 def feats(batch):return embedding(m,s.batch(batch),mode).permute(0,2,3,1).contiguous().numpy().reshape(len(batch),784,width)
 # Reuse only the frozen fit from the identical fit12 protocol if it verifies.
 prior=ROOT/'audit/p1_training_alignment/predict_frozen';reuse=None
 if m is None:
  old=json.loads((prior/'seal.json').read_text());assert old['centers_sha']==sha256(prior/'centers.npy')
  assert {r['i'] for r in old['rows'] if r['fit']}==fitset
  centers=np.load(prior/'centers.npy');reuse=dict(path=str(prior/'centers.npy'),sha256=sha256(prior/'centers.npy'))
 else:
  x=np.empty((len(fit)*784,width),np.float32)
  for j in range(0,len(fit),16):
   batch=fit[j:j+16];x[j*784:(j+len(batch))*784]=feats(batch).reshape(-1,width)
  print('FITTING',name,flush=True)
  km=KMeans(n_clusters=8,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',random_state=0,copy_x=False).fit(x);centers=km.cluster_centers_;del x
 gaps=[];sums=np.zeros((8,4),float);norms=[]
 for j in range(0,len(fit),16):
  batch=fit[j:j+16]
  for i,z in zip(batch,feats(batch)):
   ds=distances(z,centers);two=np.partition(ds,1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0]);cl=ds.argmin(1);g=geom[i];norms.append(np.linalg.norm(z,axis=1))
   for c in range(8):
    u=(cl==c)&(g[:,0]>0);sums[c,0]+=u.sum();sums[c,1:]+=g[u,1:4].sum(axis=0,dtype=np.float64)
 named=select(sums,cfg);chosen=named['selected_cluster'];temp=max(float(np.median(np.concatenate(gaps)))/np.log(4),1e-6)
 y,x=np.mgrid[-3:4,-3:4];disk=x*x+y*y<=9
 def morph(a):return ndi.binary_closing(np.pad(ndi.binary_fill_holes(largest(a)),3),structure=disk)[3:-3,3:-3]
 rows=[];areas=[];prob=[];start=time.monotonic();print('PREDICT',name,'N2',chosen,'temp',temp,flush=True)
 for j in range(0,len(ids),16):
  batch=ids[j:j+16]
  for i,z in zip(batch,feats(batch)):
   r=s.records[i];raw,field=fields(z,centers,temp,chosen)
   hard=inverse_grid(raw==chosen if chosen is not None else np.zeros((28,28)),r,mode='nearest')>.5
   im=load_image(r['image'],cfg);soft=inverse_grid(field,r);filtered=guided(im,soft,25,.01)
   masks=[hard]+[soft>=t for t in TAUS]+[morph(soft>=t) for t in TAUS]+[morph(filtered>=t) for t in TAUS]
   bits=np.stack([np.packbits(a,axis=-1) for a in masks]);file=pd/f'{i}.npz';np.savez_compressed(file,bits=bits)
   areas.append([int(a.sum()) for a in masks]);prob.append([float(soft.min()),float(soft.max()),float(soft.mean()),float(filtered.min()),float(filtered.max()),float(filtered.mean())])
   rows.append(dict(i=i,sample=r['sample_id'],patient=r['patient'],fit=i in fitset,sha=sha256(file)))
  if j%160==0:print(name,j,'/',len(ids),flush=True)
 np.save(dest/'centers.npy',centers)
 write_json(dest/'diagnostics.json',dict(areas=areas,probability_ranges=prob,norm_quantiles=np.quantile(np.concatenate(norms),[0,.05,.5,.95,1]).tolist(),seconds=time.monotonic()-start))
 write_json(dest/'seal.json',dict(readout=name,rows=rows,taus=TAUS,stages=['hard','soft_threshold','soft_morph','guided_F1'],naming=named,temperature=temp,labels_opened=0,checkpoint=checkpoint,centers_sha=sha256(dest/'centers.npy'),reused_frozen_fit=reuse,protocol=sha256(HERE/'PROTOCOL.md'),script=sha256(Path(__file__))))
 print('SEALED',name,flush=True)
