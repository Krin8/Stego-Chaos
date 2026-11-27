"""One complete frozen five-seed readout unit (KMeans seed0); no labels."""
from runtime import *
import struct,zlib
from src2.preprocessing import crop_image,image_tensor
from src2.backbone import load_backbone
ns=dict(np=np,torch=torch,F=F,nd=ndi,Path=Path,struct=struct,zlib=zlib,track=track)
selected(P/'copied/e2_inherited.py',['image','inverse','guided','disk','finish'],ns)
image,inverse,guided,finish=[ns[n] for n in ['image','inverse','guided','finish']]
def dist(x,c):return np.maximum(0,(x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*x@c.T)
def main():
 overlap();folder=O/'frozen_seed0';folder.mkdir(exist_ok=False);start=time.monotonic();raw=Rows(A/'improve/B2_448_features.npy',ALL)
 def get(i):return F.normalize(torch.from_numpy(raw[i]).reshape(28,28,768).permute(2,0,1)[None],dim=1)[0].permute(1,2,0).reshape(784,768).numpy()
 work=folder/'kmeans_work.npy';x=np.lib.format.open_memmap(work,mode='w+',dtype=np.float32,shape=(len(FIT)*784,768))
 for j,i in enumerate(FIT):x[j*784:(j+1)*784]=get(i)
 x.flush();fitstart=time.monotonic();print('KMEANS START',flush=True)
 km=KMeans(n_clusters=8,random_state=0,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',copy_x=False).fit(x)
 fitsec=time.monotonic()-fitstart;centers=km.cluster_centers_.copy();np.save(folder/'centers.npy',centers);del x;work.unlink();print('KMEANS DONE',fitsec,flush=True)
 geom=Rows(A/'naming/body_patch_geometry.npy',FIT);xy=Rows(A/'naming/patch_centres_xy.npy',FIT);totals=np.zeros((8,4),'d');nearest=[[] for _ in range(8)];gaps=[];usage=np.zeros(8,'int64')
 for i in FIT:
  xx=get(i);d=dist(xx,centers);lab=d.argmin(1);g=geom[i];bt=np.flatnonzero(g[:,0]>0);two=np.partition(d,1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0]);usage+=np.bincount(lab,minlength=8)
  for c in range(8):
   choose=bt[lab[bt]==c];totals[c,0]+=len(choose);totals[c,1:]+=g[choose,1:4].astype('d').sum(0)
   order=np.argsort(d[bt,c],kind='stable')[:200];nearest[c]=sorted(nearest[c]+[(float(d[t,c]),i,int(t)) for t in bt[order]])[:200]
 temperature=max(1e-6,float(np.median(np.concatenate(gaps)))/float(np.log(4)));stats=[]
 for c in range(8):
  count=totals[c,0];xx,yy,hu=totals[c,1:]/count if count else [0,0,0];stats.append(dict(cluster=c,area=float(count/max(1,totals[:,0].sum())),centroid_x=float(xx),centroid_y=float(yy),mean_HU=float(hu),candidate=bool(count and xx<.5 and yy<.6 and 40<=hu<=180)))
 candidates=[s for s in stats if s['candidate']];n2=max(candidates,key=lambda x:x['area'])['cluster'] if candidates else None
 text=np.load(track(O/'text_embeddings.npy'));cfg=config(0);cfg224=config(0);cfg224['preprocessing']=dict(cfg224['preprocessing'],resolution=224)
 net=load_backbone(cfg).to('mps').eval().requires_grad_(False);unique=sorted({(i,t) for group in nearest for d,i,t in group});emb={};cache={};namingstart=time.monotonic()
 with torch.inference_mode():
  for st in range(0,len(unique),16):
   keys=unique[st:st+16];batch=[]
   for i,t in keys:
    assert i in FIT
    if i not in cache:cache={i:image(O/'images'/Path(REC[i]['image']).name)}
    cx,cy=xy[i][t];box=[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112];batch.append(image_tensor(crop_image(cache[i],box),cfg224))
   e=net.encode_image(torch.stack(batch).to('mps'),normalize=True).cpu().numpy()
   for key,v in zip(keys,e):emb[key]=v
 del net;torch.mps.empty_cache()
 avg=np.stack([np.stack([emb[(i,t)] for d,i,t in group]).mean(0) for group in nearest]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12);sim=avg@text.T;sd=sim.std(0,keepdims=True);z=np.divide(sim-sim.mean(0,keepdims=True),sd,out=np.zeros_like(sim),where=sd>0);n1=int(z[:,0].argmax());n3=n1 if n1==n2 else None
 namingsec=time.monotonic()-namingstart;print('NAMING DONE',n1,n2,n3,namingsec,flush=True)
 put(folder.relative_to(O)/'naming.json',dict(N1=n1,N2=n2,N3=n3,clusters=stats,temperature=temperature,nearest=nearest,cosine=sim,z_scores=z))
 taus=[.5,.4,.3,.25,.2,.15,.1];out=np.empty((len(taus),len(ALL),6272),'B');take=np.arange(224)*512//224;predstart=time.monotonic()
 for j,i in enumerate(ALL):
  xx=get(i);dd=dist(xx,centers);w=np.exp(-(dd-dd.min(1,keepdims=True))/temperature);w/=w.sum(1,keepdims=True)
  field=w[:,n3].reshape(28,28) if n3 is not None else np.zeros((28,28),'f');im=image(O/'images'/Path(REC[i]['image']).name);gf=guided(im,inverse(field,REC[i]['box']))
  for k,tau in enumerate(taus):
   pred=finish(gf>=tau);out[k,j]=np.packbits(pred[np.ix_(take,take)])
  if (j+1)%200==0:print('PREDICTIONS',j+1,len(ALL),flush=True)
 np.savez_compressed(folder/'predictions.npz',masks=out)
 put(folder.relative_to(O)/'seal.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol=sha(P/'PROTOCOL.md'),seed=0,indices=ALL,fit_indices=FIT,heldout_indices=HELD,thresholds=taus,label_opens=0,seconds=time.monotonic()-start,kmeans_seconds=fitsec,naming_seconds=namingsec,prediction_seconds=time.monotonic()-predstart,files={q.name:sha(q) for q in folder.iterdir() if q.is_file()}))
 print('READOUT SEALED',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
