"""Fit and name K8 on fit12 and seal each native prediction, without labels."""
from run_heads import FitStore,out,root
from src2.utils import labels_closed,load_config,setup,sha256,write_json
from src2.clustering import distances,fields,embed
from src2.preprocessing import load_image,inverse_grid
from src2.postprocessing import guided,largest
from src2.naming import select
from src2.modules import StegoHead
import numpy as np,torch,json,sys,time
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
def predict(arm):
 cfg=load_config(root/'src2/configs/train_config.yaml');setup(cfg);store=FitStore(cfg)
 fit=store.indices('train')
 ids=[i for i,r in enumerate(store.records) if r['split']=='train']; held=sorted(set(ids)-set(fit))
 assert {store.records[i]['patient'] for i in held}=={'2','18','23','27'}
 src=root/'audit/naming';geo=src/'body_patch_geometry.npy'
 manifest=json.loads((src/'stageA_manifest.json').read_text())
 assert sha256(geo)==manifest['output_sha256'][geo.name]
 geom=np.load(geo,mmap_mode='r')
 dest=out/('predict_'+arm);dest.mkdir(exist_ok=True);pred=dest/'predictions';pred.mkdir()
 if arm!='frozen':
  m=StegoHead().eval().requires_grad_(False)
  state=torch.load(out/arm/'final.pt',weights_only=True,map_location='cpu');assert state['step']==500
  m.load_state_dict(state['state_dict'],strict=True)
 width=768 if arm=='frozen' else 70
 # Index only historical training patients. Fit12 populate the fitting matrix.
 def features(batch):
  b=store.batch(batch)
  if arm=='frozen':return b.permute(0,2,3,1).contiguous().numpy().reshape(len(batch),784,width)
  return embed(m,b).reshape(len(batch),784,width)
 work=np.empty((len(fit),784,width),np.float32)
 for j in range(0,len(fit),16):
  batch=fit[j:j+16];work[j:j+len(batch)]=features(batch)
 x=work.reshape(-1,width)
 with threadpool_limits(limits=3):
  km=KMeans(n_clusters=8,n_init=3,max_iter=100,tol=.0001,algorithm='lloyd',random_state=0,copy_x=False).fit(x)
 centers=km.cluster_centers_
 # Use fresh embeddings after copy_x=False KMeans restores its temporary input.
 gaps=[];sums=np.zeros((8,4),float)
 for j in range(0,len(fit),16):
  batch=fit[j:j+16]
  for i,z in zip(batch,features(batch)):
   ds=distances(z,centers);two=np.partition(ds,1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0]);cl=ds.argmin(1);g=geom[i]
   for c in range(8):
    u=(cl==c)&(g[:,0]>0);sums[c,0]+=u.sum();sums[c,1:]+=g[u,1:4].sum(axis=0,dtype=np.float64)
 del x,work
 named=select(sums,cfg);c=named['selected_cluster'];temp=max(float(np.median(np.concatenate(gaps)))/np.log(4),1e-6)
 taus=[.5,.4,.3,.25,.2,.15];y,x=np.mgrid[-3:4,-3:4];disk=x*x+y*y<=9
 print(arm,'N2',c,flush=True)
 rows=[]
 for j in range(0,len(ids),16):
  batch=ids[j:j+16]
  for i,z in zip(batch,features(batch)):
   r=store.records[i];assert r['split']=='train'
   if c is None:bits=np.zeros((6,512,64),np.uint8)
   else:
    im=load_image(r['image'],cfg);_,field=fields(z,centers,temp,c)
    v=guided(im,inverse_grid(field,r),25,.01)
    bits=np.stack([np.packbits(ndi.binary_closing(np.pad(ndi.binary_fill_holes(largest(v>=t)),3),structure=disk)[3:-3,3:-3],axis=-1) for t in taus])
   file=pred/f'{i}.npz';np.savez_compressed(file,bits=bits)
   rows.append(dict(i=i,sample=r['sample_id'],patient=r['patient'],fit=i in fit,sha=sha256(file)))
 np.save(dest/'centers.npy',centers)
 write_json(dest/'seal.json',dict(arm=arm,rows=rows,taus=taus,naming=named,temperature=temp,labels_opened=0,checkpoint=None if arm=='frozen' else sha256(out/arm/'final.pt'),centers_sha=sha256(dest/'centers.npy'),protocol=sha256(out/'PROTOCOL.md')))
 print(arm,'sealed',len(rows),flush=True)
if __name__=='__main__':
 with labels_closed():
  for arm in sys.argv[1:]:predict(arm)
