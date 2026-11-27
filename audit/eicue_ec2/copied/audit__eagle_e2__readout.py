"""Fit12-only prototype/K8 naming and sealed predictions; never reads GT."""
from common import *
from sklearn.cluster import KMeans
from src2.preprocessing import crop_image,image_tensor
from src2.backbone import load_backbone

def source(kind,seed,step):
 if kind=='E0' or step==0:
  raw=Rows(A/'improve/B2_448_features.npy',ALL)
  return (lambda i:flat(token(raw,i))) if kind=='E0' else (lambda i:flat(F.normalize(token(raw,i)+0,dim=1)))
 q=P/f'E1b_seed{seed}'/f'codes{step:04}.npy';verify(q,read(q.with_suffix('.json'))['sha256'])
 arr=np.load(q,mmap_mode='r',allow_pickle=False);lookup={i:j for j,i in enumerate(ALL)}
 return lambda i:np.array(arr[lookup[i]])
def dist(x,c):return np.maximum(0,(x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*x@c.T)
def predict(kind,seed,step):
 start=time.monotonic();folder=P/f'{kind}_seed{seed}'/f'readout{step:04}';folder.mkdir(parents=True,exist_ok=False)
 get=source(kind,seed,step);cues=np.load(PF/'cues.npy');sums=np.zeros((9,768),'d');ns=np.zeros(9,int)
 for j,i in enumerate(FIT):
  m,ix=medoids(get(i),cues[j]);sums+=m;ns+=ix>=0
 present=ns>0;proto=sums[present]/ns[present,None];proto=(proto/np.linalg.norm(proto,axis=1,keepdims=True)).astype('f');liver=int(np.flatnonzero(np.flatnonzero(present)==8)[0]);np.save(folder/'prototypes.npy',proto)
 # Only newly created disposable workspace is modified by sklearn.
 work=folder/'kmeans_work.npy';x=np.lib.format.open_memmap(work,mode='w+',dtype=np.float32,shape=(len(FIT)*784,768))
 for j,i in enumerate(FIT):x[j*784:(j+1)*784]=get(i)
 x.flush();fitstart=time.monotonic();print('kmeans start',kind,seed,step,flush=True)
 km=KMeans(n_clusters=8,random_state=seed,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',copy_x=False).fit(x)
 fitsec=time.monotonic()-fitstart;centers=km.cluster_centers_.copy();np.save(folder/'k8_centers.npy',centers);del x;work.unlink()
 geom=Rows(A/'naming/body_patch_geometry.npy',FIT);xy=Rows(A/'naming/patch_centres_xy.npy',FIT)
 totals=np.zeros((8,4),'d');nearest=[[] for _ in range(8)];gaps=[];usage=np.zeros(8,'int64');stdev=[];vmeans=[]
 for i in FIT:
  xx=get(i);d=dist(xx,centers);lab=d.argmin(1);g=geom[i];bt=np.flatnonzero(g[:,0]>0);two=np.partition(d,1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0]);usage+=np.bincount(lab,minlength=8)
  stdev.append(float(xx.std(0,ddof=0).mean()));v=xx.mean(0);vmeans.append(v/max(1e-12,np.linalg.norm(v)))
  for c in range(8):
   choose=bt[lab[bt]==c];totals[c,0]+=len(choose);totals[c,1:]+=g[choose,1:4].astype('d').sum(0)
   order=np.argsort(d[bt,c],kind='stable')[:200];nearest[c]=sorted(nearest[c]+[(float(d[t,c]),i,int(t)) for t in bt[order]])[:200]
 temperature=max(1e-6,float(np.median(np.concatenate(gaps)))/float(np.log(4)))
 stats=[]
 for c in range(8):
  count=totals[c,0];xx,yy,hu=totals[c,1:]/count if count else [0,0,0];stats.append(dict(cluster=c,body_patches=int(count),area=float(count/max(1,totals[:,0].sum())),centroid_x=float(xx),centroid_y=float(yy),mean_HU=float(hu),candidate=bool(count and xx<.5 and yy<.6 and 40<=hu<=180)))
 cand=[r for r in stats if r['candidate']];n2=max(cand,key=lambda r:r['area'])['cluster'] if cand else None
 text=np.load(track(PF/'text_embeddings.npy','99a139219c56eb8d162404c74bfb5cf5d56323c942badf58040585809141b7f2'))
 cfg=config(seed);cfg224=config(seed);cfg224['preprocessing']=dict(cfg224['preprocessing'],resolution=224)
 net=load_backbone(cfg).to('mps').eval().requires_grad_(False);unique=sorted({(i,t) for items in nearest for d,i,t in items});embeddings={};cache={}
 with torch.inference_mode():
  for st in range(0,len(unique),16):
   keys=unique[st:st+16];batch=[]
   for i,t in keys:
    assert i in FIT
    if i not in cache:cache={i:image(REC[i]['image'])}
    cx,cy=xy[i][t];box=[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112];batch.append(image_tensor(crop_image(cache[i],box),cfg224))
   e=net.encode_image(torch.stack(batch).to('mps'),normalize=True).cpu().numpy()
   for key,v in zip(keys,e):embeddings[key]=v
 del net;torch.mps.empty_cache()
 avg=np.stack([np.stack([embeddings[(i,t)] for d,i,t in nn]).mean(0) for nn in nearest]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12);sim=avg@text.T;sd=sim.std(0,keepdims=True);z=np.divide(sim-sim.mean(0,keepdims=True),sd,out=np.zeros_like(sim),where=sd>0);n1=int(z[:,0].argmax());n3=n1 if n1==n2 else None
 names=dict(N1=n1,N2=n2,N3=n3,clusters=stats,cosine=sim.tolist(),z_scores=z.tolist(),temperature=temperature,fit_patients=FITPAT,nearest=nearest)
 put(folder/'naming.json',names)
 means=np.stack(vmeans);cos=float(((means.sum(0)**2).sum()-len(means))/(len(means)*(len(means)-1)));fr=usage/usage.sum()
 put(folder/'fit_metrics.json',dict(code_std=float(np.mean(stdev)),cross_image_cosine=cos,cluster_usage=fr.tolist(),cluster_entropy=float(-(fr*np.log(np.maximum(fr,1e-12))).sum()),active_1percent=int((fr>=.01).sum()),kmeans_seconds=fitsec,inertia=float(km.inertia_),iterations=int(km.n_iter_),labels=0))
 out={rule:np.empty((len(TAUS),len(ALL),6272),'B') for rule in ['prototype','N2','N3']};agree={rule:np.zeros((len(TAUS),len(FITPAT),2),'int64') for rule in out};r4=read(track(A/'eagle_r4/grid_seal.json'))['rows']
 for j,i in enumerate(ALL):
  xx=get(i);im=image(REC[i]['image']);pr=soft(xx,proto)[:,liver].reshape(28,28);dd=dist(xx,centers);weights=np.exp(-(dd-dd.min(1,keepdims=True))/temperature);weights/=weights.sum(1,keepdims=True)
  fields=dict(prototype=pr,N2=weights[:,n2].reshape(28,28) if n2 is not None else np.zeros((28,28),'f'),N3=weights[:,n3].reshape(28,28) if n3 is not None else np.zeros((28,28),'f'))
  teacher=None
  if i in FIT:
   with np.load(track(A/'eagle_r4/grid'/f'{i:04}.npz',r4[str(i)]['sha256'])) as zz:teacher=zz['T1_0.30'];pi=FITPAT.index(REC[i]['patient'])
  for rule,field in fields.items():
   gf=guided(im,inverse(field,REC[i]['box']))
   for k,tau in enumerate(TAUS):
    pred=pack(finish(gf>=tau));out[rule][k,j]=pred
    if teacher is not None:agree[rule][k,pi]+=[int(np.unpackbits(pred&teacher).sum()),int(np.unpackbits(pred|teacher).sum())]
  if (j+1)%200==0:print('readout',kind,seed,step,j+1,flush=True)
 for rule,m in out.items():np.savez_compressed(folder/f'{rule}.npz',masks=m)
 put(folder/'teacher_agreement.json',{rule:{str(t):{pt:float(100*a/max(1,b)) for pt,(a,b) in zip(FITPAT,vals[k])} for k,t in enumerate(TAUS)} for rule,vals in agree.items()})
 put(folder/'seal.json',dict(utc=stamp(),kind=kind,seed=seed,step=step,indices=ALL,fit_indices=FIT,heldout_indices=HELD,taus=TAUS,label_reads=0,seconds=time.monotonic()-start,files={q.name:sha(q) for q in folder.iterdir() if q.is_file()}));seal(folder/'seal.json');print('sealed',folder,flush=True)
if __name__=='__main__':predict(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
