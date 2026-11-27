from common import *
import time
from sklearn.cluster import KMeans
from types import SimpleNamespace
variant,held=sys.argv[1:3];D=OUT/'phaseB';dest=D/'lopo'/variant/held;dest.mkdir(parents=True)
R=guard(labels=False);started=now();timer=time.monotonic()
rr=read(ROOT/'audit/naming/image_records.json');geom=np.load(ROOT/'audit/naming/body_patch_geometry.npy',mmap_mode='r');xy=np.load(ROOT/'audit/naming/patch_centres_xy.npy',mmap_mode='r');feat=np.load(D/(variant+'_features.npy'),mmap_mode='r')
fit=[i for i,r in enumerate(rr) if r['split']=='train' and str(r['patient'])!=held];test=[i for i,r in enumerate(rr) if r['split']=='train' and str(r['patient'])==held]
assert len({str(rr[i]['patient']) for i in fit})==15 and len(test)>0
n=sum(int((geom[i,:,0]>0).sum()) for i in fit);sample=np.empty((n,768),np.float32);cur=0
for i in fit:
 a=np.asarray(feat[i],np.float32)[geom[i,:,0]>0];sample[cur:cur+len(a)]=a;cur+=len(a)
km=KMeans(n_clusters=8,random_state=0,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd').fit(sample);centers=km.cluster_centers_;del km
# Identical median nearest-two squared-distance gap on fit body tokens.
gaps=[]
for start in range(0,len(sample),65536):
 d=distances(sample[start:start+65536],centers);two=np.partition(d,1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0])
temperature=max(float(np.median(np.concatenate(gaps))/np.log(4)),1e-6);del sample,gaps
sums=np.zeros((8,4),np.float64);near=[[] for _ in range(8)]
for i in fit:
 d=distances(np.asarray(feat[i],np.float32),centers);assignment=d.argmin(1);body=np.flatnonzero(geom[i,:,0]>0)
 for c in range(8):
  use=body[assignment[body]==c];sums[c,0]+=len(use);sums[c,1:]+=geom[i,use,1:4].astype(np.float64).sum(0)
  order=body[np.lexsort((body,d[body,c]))[:200]];near[c]=sorted(near[c]+[(float(d[t,c]),i,int(t)) for t in order])[:200]
stats=[]
for c in range(8):
 count=sums[c,0];x,y,h=sums[c,1:]/count if count else (1,1,0);stats.append(dict(cluster=c,body_patches=int(count),area=float(count/max(1,sums[:,0].sum())),centroid_x=float(x),centroid_y=float(y),mean_HU=float(h),candidate=bool(count and x<.5 and y<.6 and 40<=h<=180)))
possible=[v for v in stats if v['candidate']];n2=max(possible,key=lambda a:a['area'])['cluster'] if possible else None
keys=sorted({(i,t) for nn in near for _,i,t in nn});embed={}
# Original N1 image-tower crops already saved are safe to reuse; they use no labels.
def load_crops(kp,ep):
 kk=read(kp);ee=np.load(ep,mmap_mode='r')
 for j,k in enumerate(kk):
  pair=tuple(k)
  if pair in wanted:embed[pair]=np.asarray(ee[j],np.float32).copy()
wanted=set(keys);load_crops(ROOT/'audit/naming/crop_keys.json',ROOT/'audit/naming/crop_embeddings.npy')
for kp in sorted((D/'lopo').glob('*/*/crop_keys.json')):
 if kp.parent!=dest:load_crops(kp,kp.parent/'crop_embeddings.npy')
missing=[k for k in keys if k not in embed]
if missing:
 import wandb
 from modules import BiomedCLIPFeaturizer
 net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False)
 for start in range(0,len(missing),16):
  inputs=[]
  for i,t in missing[start:start+16]:
   r=rr[i]
   with Image.open(r['image']) as im:a=np.array(im,np.float32)/65535.
   x,y=xy[i,t];inputs.append(image_tensor(crop_image(a,[int(np.floor(y+.5))-56,int(np.floor(x+.5))-56,112]),224))
  with torch.inference_mode():v=net.full_model.encode_image(torch.stack(inputs),normalize=True).cpu().numpy()
  for key,value in zip(missing[start:start+16],v):embed[key]=value
 del net
# Save only new image embeddings to avoid multiplying historical caches.
if missing:dump(dest/'crop_keys.json',missing);np.save(dest/'crop_embeddings.npy',np.stack([embed[k] for k in missing]))
avg=np.stack([np.stack([embed[(i,t)] for _,i,t in nn]).mean(0) for nn in near]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12);texts=np.load(ROOT/'audit/naming/text_embeddings.npy');sim=avg@texts.T;sd=sim.std(0,keepdims=True);z=np.divide(sim-sim.mean(0,keepdims=True),sd,out=np.zeros_like(sim),where=sd>0);n1=int(z[:,0].argmax());selected=n1 if n1==n2 else None
np.save(dest/'centers.npy',centers);dump(dest/'fit.json',dict(variant=variant,held_patient=held,fit_patient_ids=sorted({str(rr[i]['patient']) for i in fit},key=int),fit_indices=fit,test_indices=test,fit_tokens=n,temperature=temperature,N1=n1,N2=n2,N3=selected,stats=stats,cosines=sim.tolist(),zscores=z.tolist(),nearest=near,seconds_before_prediction=time.monotonic()-timer))
packed=np.lib.format.open_memmap(dest/'predictions.npy',mode='w+',dtype=np.uint8,shape=(len(test),2,32768));meta=dict(liver_clusters=[] if selected is None else [selected],temperature=temperature)
for j,i in enumerate(test):
 r=rr[i]
 with Image.open(r['image']) as im:a=np.array(im,np.float32)/65535.
 hard,f1=predict_features(np.asarray(feat[i],np.float32),a,r,centers,meta)
 packed[j,0]=np.packbits(hard.ravel());packed[j,1]=np.packbits(f1.ravel())
packed.flush();del packed
dump(dest/'ledger.json',R);files={p.name:sha(p) for p in dest.iterdir() if p.is_file()};dump(dest/'manifest.json',dict(started=started,sealed=now(),labels_read=False,files=files,script_sha256=sha(__file__),feature_extraction_manifest_sha256=sha(D/'extraction_manifest.json'),declaration_sha256=sha(OUT/'DECLARED.md'),seconds=time.monotonic()-timer));print('FOLD_SEALED',variant,held,'N1/N2/N3',n1,n2,selected,'seconds',time.monotonic()-timer,flush=True)
