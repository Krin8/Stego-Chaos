from lib import *
import numpy as np
from scipy import ndimage as nd
arm,seed=sys.argv[1:];folder=P/f'{arm}_seed{seed}';out=folder/'readout'
d=verified(out/'seal.json')
for f,h in d['files'].items():valid(out/f,h)
records=read(A/'naming/image_records.json');ids=d['ids'];assert ids==[i for i,r in enumerate(records) if r['split']=='train']
patients=np.array([records[i]['patient'] for i in ids]);pts=sorted(set(patients),key=int)
ms=[np.load(out/f'{b:04}.npz')['masks'] for b in steps];counts=np.zeros((5,7,len(ids),5),np.int64)
src=A/'improve/scoring_masks_224.npy'
with src.open('rb',buffering=0) as f,(folder/'score_labels.jsonl').open('x') as log:
 assert np.lib.format.read_magic(f)==(1,0)
 shape,order,dt=np.lib.format.read_array_header_1_0(f);assert shape==(len(records),224,224) and not order and dt==np.uint8
 offset=f.tell();f.seek(0);head=f.read(offset);log.write(json.dumps(dict(path=str(src),header_bytes=offset,sha256=hashlib.sha256(head).hexdigest()))+'\n')
 pc=np.unpackbits(np.arange(256,dtype='B')[:,None],axis=1).sum(1).astype('B')
 for j,i in enumerate(ids):
  assert records[i]['split']=='train' and i<1869;pos=offset+i*224**2;f.seek(pos);raw=f.read(224**2);assert len(raw)==224**2
  log.write(json.dumps(dict(index=i,patient=records[i]['patient'],offset=pos,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))+'\n')
  y=np.frombuffer(raw,np.uint8).reshape(224,224)>0;edge=y&~nd.binary_erosion(y,np.ones((3,3)));band=np.packbits(nd.distance_transform_edt(~edge)<=8) if edge.any() else np.zeros(6272,'B');gt=np.packbits(y)
  for l,m in enumerate(ms):
   z=m[:,j];fp=z&~gt;fn=gt&~z
   counts[l,:,j]=np.stack([pc[a].sum(1) for a in (z&gt,fp,fn,fp&band,fn&band)],axis=1)
def metric(a):
 t,f,n=a[:,:3].sum(0);return [100*t/max(1,t+f+n),200*t/max(1,2*t+f+n)]
result={}
for l,b in enumerate(steps):
 result[str(b)]={}
 for k,t in enumerate(taus):
  a=counts[l,k];area=a[:,0]+a[:,2];lo,hi=np.quantile(area,[1/3,2/3])
  patient={pt:metric(a[patients==pt]) for pt in pts};v=np.array(list(patient.values()))
  tp,fp,fn,fb,nb=a.sum(0)
  result[str(b)][t]=dict(patient=patient,mean=v.mean(0),sd=v.std(0,ddof=1),errors=[fb,fp-fb,nb,fn-nb],strata={name:np.mean([metric(a[mask&(patients==pt)]) for pt in pts if (mask&(patients==pt)).any()],axis=0) for name,mask in [('tiny',area<=lo),('medium',(area>lo)&(area<=hi)),('large',area>hi)]})
put(folder/'scores.json',result)
