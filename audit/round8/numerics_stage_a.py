from v3 import *
from functools import lru_cache
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment
import common
reuse(MRI/'common.py',['predict']);old_predict=common.predict
R=guard(labels=False);started=now();dest=OUT/'numerics';dest.mkdir();model=Model();base=MRI/'T1DUAL';r5=ROOT/'audit/round5';src=r5/'phaseB/mri/T1DUAL/original'
verified=verify_from_manifest(r5,'round5_manifest.json',['phaseB/mri/T1DUAL/original/'+n for n in ['B12_features.npy','records.json']]);oldseal=read(MRI/'stageA_manifest.json')
for n in ['records.json','geometry.npy','centres_xy.npy','text_embeddings.npy']:
 assert sha(base/n)==oldseal['outputs']['T1DUAL/'+n];verified[str(base/n)]=sha(base/n)
rr=read(base/'records.json');assert rr==read(src/'records.json');dump(dest/'records.json',rr);geom=np.load(base/'geometry.npy');xy=np.load(base/'centres_xy.npy');texts=np.load(base/'text_embeddings.npy')
@lru_cache(maxsize=12)
def plane(i):return normalize(rr[i]['dicom'])[0]
fresh=np.lib.format.open_memmap(dest/'B12_fp32.npy',mode='w+',dtype=np.float32,shape=(len(rr),784,768))
for start in range(0,len(rr),8):
 ids=list(range(start,min(start+8,len(rr))));inp=torch.stack([image_tensor(crop_image(plane(i),rr[i]['box']),448) for i in ids]);fresh[ids]=model.extract(inp,source='B12',fp16=False)
fresh.flush();features={'fp32':fresh,'fp16-cache':np.load(src/'B12_features.npy',mmap_mode='r')};embed={};grids={};fits={}
for variant,feat in features.items():
 folder=dest/variant;folder.mkdir();sample=np.asarray(feat,dtype=np.float32).reshape(-1,768).copy();km=KMeans(n_clusters=8,random_state=0,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',copy_x=True).fit(sample);centers=km.cluster_centers_;del sample
 sums=np.zeros((8,3),np.float64);near=[[] for _ in range(8)];gaps=[];raw=np.empty((len(rr),28,28),np.uint8)
 for i,r in enumerate(rr):
  d=distances(np.asarray(feat[i],np.float32),centers);a=d.argmin(1);raw[i]=a.reshape(28,28);body=np.flatnonzero(geom[i,:,0]>0);two=np.partition(d,1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0])
  for c in range(8):
   use=body[a[body]==c];area=geom[i,use,0].astype(np.float64);sums[c,0]+=area.sum();sums[c,1:]+=(geom[i,use,1:]*area[:,None]).sum(0);order=body[np.lexsort((body,d[body,c]))[:200]];near[c]=sorted(near[c]+[(float(d[t,c]),i,int(t)) for t in order])[:200]
 temp=max(1e-6,float(np.median(np.concatenate(gaps)))/np.log(4));n2,stats=select_n2(sums);keys=sorted({(i,t) for nn in near for _,i,t in nn});missing=[k for k in keys if k not in embed]
 for start in range(0,len(missing),16):
  ks=missing[start:start+16];inputs=[]
  for i,t in ks:
   cx,cy=xy[i,t];inputs.append(image_tensor(crop_image(plane(i),[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112]),224))
  with torch.inference_mode():e=model.net.full_model.encode_image(torch.stack(inputs),normalize=True).numpy()
  for k,v in zip(ks,e):embed[k]=v
 avg=np.stack([np.stack([embed[i,t] for _,i,t in nn]).mean(0) for nn in near]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12);cos=avg@texts.T;sd=cos.std(0,keepdims=True);z=np.divide(cos-cos.mean(0,keepdims=True),sd,out=np.zeros_like(cos),where=sd>0);n1={o:int(z[:,WORDS.index(o)].argmax()) for o in ['liver','spleen','kidney']};n3={o:n1[o] if n1[o]==n2[o] else None for o in n1}
 fit=dict(N1=n1,N2=n2,N3=n3,temperature=temp,seed=0,n_init=3,max_iter=100,tol=1e-4,copy_x=True,algorithm='lloyd',fit_tokens=len(rr)*784,zscores=z.tolist());dump(folder/'fit.json',fit);np.save(folder/'centers.npy',centers);np.save(folder/'raw_clusters.npy',raw);grids[variant]=raw;fits[variant]=fit
 arr=np.lib.format.open_memmap(folder/'predictions.npy',mode='w+',dtype=np.uint8,shape=(len(rr),2,4,12800))
 for i,r in enumerate(rr):
  p=old_predict(np.asarray(feat[i],np.float32),plane(i),r,centers,temp,n3)[1];arr[i]=pack(np.stack([p['hard'],p['soft_f1']]),320)
 arr.flush();print('NUMERICS_FIT_DONE',variant,n3,flush=True)
a,b=grids.values();conf=np.bincount(a.astype(int).ravel()*8+b.ravel(),minlength=64).reshape(8,8);ri,ci=linear_sum_assignment(-conf)
maxdiff=0.;sq=0.;n=0;exact=True
for i in range(len(rr)):
 x=np.asarray(features['fp32'][i]);y=np.asarray(features['fp16-cache'][i],np.float32);maxdiff=max(maxdiff,float(np.abs(x-y).max()));sq+=np.square(x-y,dtype=np.float64).sum();n+=x.size;exact &= np.array_equal(x.astype(np.float16),features['fp16-cache'][i])
dump(dest/'comparison.json',dict(ARI=float(adjusted_rand_score(a.ravel(),b.ravel())),matched_fraction=float(conf[ri,ci].sum()/conf.sum()),contingency=conf.tolist(),max_abs=maxdiff,rms=float((sq/n)**.5),cache_equals_rounded_fresh=bool(exact),fits=fits,verified=verified))
dump(dest/'index.json',{v:dict(kind='packed',path=str(dest/v/'predictions.npy')) for v in features});dump(dest/'ledger.json',dict(started=started,finished=now(),labels_read=False,reads=R));print('NUMERICS_COMPLETE',flush=True)
