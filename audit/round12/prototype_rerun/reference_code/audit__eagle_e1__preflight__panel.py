from pathlib import Path
import sys,os,time,hashlib,json
import numpy as np
import torch
from scipy import ndimage as nd
p=Path(__file__).resolve().parent
gate=p.parent
audit=gate.parent
root=audit.parent
sys.path[:0]=[str(gate),str(audit/'eagle_r2b')]
from residual_head import ResidualHead
import inherited as s
F=torch.nn.functional
torch.set_num_threads(2)
def sha(q):
 with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(q):return json.loads(q.read_text())
def put(name,obj):(p/name).write_text(json.dumps(obj,indent=1,allow_nan=False))
inputs={}
def track(q,want=None):
 h=sha(q)
 if want is not None:assert want==h,q
 inputs[str(q)]=h;return q
track(gate/'PROTOCOL.md',(gate/'PROTOCOL.sha256').read_text().split()[0])
for q in [gate/'residual_head.py',Path(__file__),audit/'eagle_r2b/inherited.py']:track(q)
prev=read(track(gate/'amended_input_hashes.json'))
naming=audit/'naming'
nmanifest=read(track(naming/'stageA_manifest.json',(naming/'stageA_manifest.sha256').read_text().split()[0]))['output_sha256']
def namingfile(f):return track(naming/f,nmanifest[f])
records=read(namingfile('image_records.json'))
grids=np.load(namingfile('inductive_s0_grids.npy'),mmap_mode='r')
temp=read(namingfile('inductive_s0_naming.json'))['temperature']
def hashedarr(rel):return np.load(track(root/rel,prev[rel]),mmap_mode='r')
tokens=hashedarr('audit/improve/B2_448_features.npy')
keys=hashedarr('audit/eagle_diag/sample_keys.npy')
plan=read(track(audit/'eagle_diag/feature_plan.json',prev['audit/eagle_diag/feature_plan.json']))
panel=list(dict.fromkeys(plan['anchors']))[:8]
r4=audit/'eagle_r4';r3=audit/'eagle_r3'
r4hash=read(track(r4/'manifest.json',(r4/'MANIFEST.sha256').read_text().split()[0]))
sealed=read(track(r4/'grid_seal.json',r4hash['grid_seal.json']))['rows']
r3hash=read(track(r3/'manifest.json',(r3/'MANIFEST.sha256').read_text().split()[0]))
source=read(track(r3/'prediction_seal.json',r3hash['prediction_seal.json']))['rows']
ids=[i for i,r in enumerate(records) if r['split']=='train']
assert set(map(int,sealed))==set(ids)
take=np.arange(224)*512//224
def pack(m):return np.packbits(m[np.ix_(take,take)])
def patch(mask,box):
 y,x,n=box
 # PyTorch nearest resize maps j to floor(j * source/448)
 a=np.arange(448)*n//448
 yy=y+a;xx=x+a
 small=mask[np.ix_(np.clip(yy,0,511),np.clip(xx,0,511))] & ((yy>=0)&(yy<512))[:,None] & ((xx>=0)&(xx<512))[None,:]
 return small.reshape(28,16,28,16).sum((1,3))>=128
def token(i):
 return F.normalize(torch.from_numpy(tokens[i].copy()).reshape(28,28,768).permute(2,0,1)[None],dim=1)
def flatten(x):return x[0].permute(1,2,0).reshape(784,768).numpy()
def medoids(x,c):
 out=np.zeros((9,768),np.float32);ix=np.full(9,-1)
 for k in range(9):
  sel=np.flatnonzero(c.ravel()==k)
  if not len(sel):continue
  a=x[sel].astype(np.float64);norm=(a*a).sum(1)
  d=np.sqrt(np.maximum(0,norm[:,None]+norm[None,:]-2*(a@a.T)));np.fill_diagonal(d,0)
  j=sel[np.argmin(d.sum(1))];out[k]=x[j];ix[k]=j
 return out,ix
def soft(x,centers):
 # Negative squared Euclidean logits in float64 before returning float32 probability grids.
 x=x.astype('d');c=centers.astype('d')
 d=(x*x).sum(1)[:,None]+(c*c).sum(1)[None,:]-2*x@c.T
 z=np.exp(-(d-d.min(1)[:,None])/temp)
 return (z/z.sum(1)[:,None]).astype('f')
start=time.monotonic()
cues=np.full((len(ids),28,28),9,np.uint8);sums=np.zeros((2,9,768),'d');ns=np.zeros(9,int)
moved=0;counts=np.zeros(10,int);slicecount=np.zeros(10,int)
for j,i in enumerate(ids):
 r=records[i];assert '/train/images/' in r['image'];name=f'{i:04d}.npz'
 q=audit/'eagle_gate1h/train_predictions'/name;track(q,source[str(i)]['native_sha256'])
 with np.load(q) as a:v=s.inverse(a['original_field'],r['box'])
 im=s.image(r['image']);assert s.inputs[str(Path(r['image']))]==source[str(i)]['image_sha256']
 teacher=s.finish(s.guided(im,v)>=.30)
 with np.load(track(r4/'grid'/name,sealed[str(i)]['sha256'])) as a:assert np.array_equal(pack(teacher),a['T1_0.30']),i
 labels,n=nd.label(im>.05,np.ones((3,3)));assert n
 areas=np.bincount(labels.ravel());areas[0]=0
 body=patch(nd.binary_fill_holes(labels==areas.argmax()),r['box'])
 c=np.where(body,np.where(patch(teacher,r['box']),8,grids[i].reshape(28,28)),9).astype('B')
 cues[j]=c;cnt=np.bincount(c.ravel(),minlength=10);counts+=cnt;slicecount+=cnt>0
 t=token(i);u=F.normalize(t+0.,dim=1)
 m,idx=medoids(flatten(t),c);m2,idx2=medoids(flatten(u),c)
 sums[0]+=m;sums[1]+=m2;ns+=idx>=0;moved+=int((idx!=idx2).sum())
 if (j+1)%200==0:print('fit',j+1,flush=True)
np.save(p/'cues.npy',cues);present=ns>0
centers=sums[:,present,:]/ns[present][None,:,None];centers=(centers/np.linalg.norm(centers,axis=2,keepdims=True)).astype('f')
np.save(p/'prototypes.npy',centers)
put('cue_summary.json',dict(ids=ids,counts=counts.tolist(),slice_presence=slicecount.tolist(),medoid_changes=moved,parity=len(ids),seconds=time.monotonic()-start))
liver=int(np.flatnonzero(np.flatnonzero(present)==8)[0]);models=[]
for seed in [0,1]:
 torch.manual_seed(seed);models.append(ResidualHead().eval().requires_grad_(False))
grid=[.5,.4,.3,.25,.2,.15,.1];dest=p/'e0_masks';dest.mkdir();hashes={};checks=[];start2=time.monotonic()
for j,i in enumerate(ids):
 r=records[i];im=s.image(r['image']);t=token(i);probs=soft(flatten(t),centers[0]);area=probs[:,liver].reshape(28,28)
 g=s.guided(im,s.inverse(area,r['box']));mm={f'{v:.2f}':pack(s.finish(g>=v)) for v in grid}
 q=dest/f'{i:04d}.npz';np.savez(q,**mm);hashes[str(i)]=sha(q)
 if i in panel:
  k=torch.from_numpy(keys[plan['extraction_ids'].index(i)].copy()).reshape(28,28,2304).permute(2,0,1)[None]
  for seed,h in enumerate(models):
   u=h(t,k);rr=h.residual(k);sp=soft(flatten(u),centers[1]);err=np.abs(sp-probs)
   gs=s.guided(im,s.inverse(sp[:,liver].reshape(28,28),r['box']))
   checks.append(dict(i=i,seed=seed,residual=float(rr.abs().max()),sum_bitwise=torch.equal((t+rr).view(torch.int32),t.view(torch.int32)),analytic=torch.equal(u,F.normalize(t+0.,dim=1)),token=float((u-t).abs().max()),soft=float(err[:,liver].max()),all_classes=float(err.max()),native_differences=int((s.finish(gs>=.30)!=s.finish(g>=.30)).sum()),scored_differences=int(np.unpackbits(pack(s.finish(gs>=.30))^mm['0.30']).sum())))
 if (j+1)%200==0:print('predict',j+1,flush=True)
put('init_checks.json',checks);inputs.update(s.inputs);put('prediction_inputs.json',inputs)
put('e0_seal.json',dict(rows=hashes,seconds=time.monotonic()-start2,fit_seconds=start2-start,label_reads=0,ingredients={k:sha(p/k) for k in ['cues.npy','prototypes.npy','cue_summary.json','init_checks.json','prediction_inputs.json']}))
(p/'e0_seal.sha256').write_text(sha(p/'e0_seal.json')+'  e0_seal.json\n')
print('sealed',flush=True)
