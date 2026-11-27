"""All20 CHAOS-only A1/A4 fit, exact Round12 teacher/medoid procedure; no labels."""
from runtime import OUT,ROOT,install,sha,stamp
import json,time
rr=json.loads((ROOT/'audit/naming/image_records.json').read_text());access=install('all20_fit',[r['image'] for r in rr]);started=time.monotonic()
from v31_amended import *
from sklearn.cluster import KMeans
from functools import lru_cache
import textwrap,gc,prototype_helpers as ph,refinement_helpers as rh
for n,h in read(OUT/'DECLARATION_AMENDED_MANIFEST.json')['files'].items():assert sha(OUT/n)==h,n
assert not read(OUT/'CHAOS_INPUT_AVAILABILITY.json')['unavailable'] or all(not p.endswith('.png') for p in read(OUT/'CHAOS_INPUT_AVAILABILITY.json')['unavailable'])
expected_access=read(ROOT/'audit/round12/predictions/access.json');expected={str(Path(k).resolve()):h for key in ['expected_inputs','images'] for k,h in expected_access[key].items()}
verified={}
def verify(p,h=None):
 p=Path(p);assert not p.stat().st_flags&0x40000000,('online-only',str(p));v=sha(p)
 if h is None:h=expected[str(p.resolve())]
 assert v==h,(str(p),v,h);verified[str(p)]=v;return p
naming=ROOT/'audit/naming';nm=read(naming/'stageA_manifest.json')
for n in ['image_records.json','body_patch_geometry.npy','patch_centres_xy.npy']:verify(naming/n,nm['output_sha256'][n])
geom=np.load(naming/'body_patch_geometry.npy',mmap_mode='r');xy=np.load(naming/'patch_centres_xy.npy',mmap_mode='r');feat=np.load(verify(ROOT/'audit/improve/B2_448_features.npy'),mmap_mode='r')
assert feat.shape==(2341,784,768)
verify(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')
seven=ROOT/'audit/round7';sm=read(seven/'FINAL_MANIFEST.json');texts=torch.from_numpy(np.load(verify(seven/'text_embeddings.npy',sm['files']['text_embeddings.npy'])))
@lru_cache(maxsize=16)
def plane(i):
 p=Path(rr[i]['image'])
 if str(p) not in verified:verify(p)
 with Image.open(p) as im:return np.asarray(im,np.float32)/65535.
print('INPUTS_VERIFIED',stamp(),flush=True)
model=Model();net=model.net;fit=list(range(len(rr)));test=[];seed=0;res=448;embed={};d=OUT/'chaos_all20';d.mkdir(exist_ok=False)
sourcecode=(seven/'stage_a.py').read_text();a=sourcecode.index('  t0=time.monotonic();folder=d/');b=sourcecode.index('  arr=np.lib.format.open_memmap',a)
block=textwrap.dedent(sourcecode[a:b]).replace('np.asarray(feat[i],np.float32)[geom[i,:,0]>0]','np.asarray(feat[i],np.float32)')
print('K8_FIT_BEGIN',stamp(),flush=True);exec(compile(block,str(seven/'stage_a.py'),'exec'),globals());gc.collect()
f=read(d/'k8_s0/fit.json');assert len(f['fit_patient_ids'])==20
centers=np.load(d/'k8_s0/centers.npy');ph.temp=f['temperature'];k=f['N3']
print('NAMING',f['N1'],f['N2'],k,stamp(),flush=True)
sums=np.zeros((9,768),np.float64);ns=np.zeros(9,np.int64);counts=np.zeros(10,np.int64);teacher_hashes={}
for i in fit:
 if k is None:counts[9]+=784;continue
 im=plane(i);ds=distances(np.asarray(feat[i],np.float32),centers);grid=ds.argmin(1).reshape(28,28)
 w=np.exp(-(ds-ds.min(1,keepdims=True))/ph.temp);w/=w.sum(1,keepdims=True)
 mask=rh.finish(rh.guided(im,rh.inverse(w[:,k].reshape(28,28),rr[i]['box']))>=.30)
 teacher_hashes[str(i)]=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
 lab,n=ndi.label(im>.05,np.ones((3,3),int));assert n
 ar=np.bincount(lab.ravel());ar[0]=0;body=ph.patch(ndi.binary_fill_holes(lab==ar.argmax()),rr[i]['box'])
 cue=np.where(body,np.where(ph.patch(mask,rr[i]['box']),8,grid),9).astype('B');counts+=np.bincount(cue.ravel(),minlength=10)
 x=torch.from_numpy(np.asarray(feat[i],np.float32).copy()).reshape(28,28,768).permute(2,0,1)[None];x=F.normalize(x,dim=1)[0].permute(1,2,0).reshape(784,768).numpy()
 med,ix=ph.medoids(x,cue);sums+=med;ns+=ix>=0
 if i%200==0:print('MEDOIDS',i,len(fit),stamp(),flush=True)
present=np.flatnonzero(ns>0);protos=sums[present]/ns[present,None] if len(present) else np.zeros((0,768))
if len(present):protos=(protos/np.linalg.norm(protos,axis=1,keepdims=True)).astype('f')
liver=int(np.flatnonzero(present==8)[0]) if 8 in present else None
np.save(d/'prototypes.npy',protos)
dump(d/'prototype_fit.json',dict(fit_indices=fit,fit_patients=f['fit_patient_ids'],present_classes=present.tolist(),liver_index=liver,cue_counts=counts.tolist(),class_image_counts=ns.tolist(),teacher_mask_sha256=teacher_hashes,teacher_threshold=.30,temperature=ph.temp,feature_source='B12',N1=f['N1'],N2=f['N2'],N3=k,label_opens=0,seconds=time.monotonic()-started))
dump(d/'INPUTS.json',verified)
dump(d/'ASSET_SEAL.json',dict(timestamp=stamp(),files={str(p.relative_to(d)):sha(p) for p in d.rglob('*') if p.is_file()},declaration=sha(OUT/'DECLARED_EXTERNAL.md'),external_image_opens=0,label_opens=0))
print('ALL20_SEALED',sha(d/'ASSET_SEAL.json'),stamp(),flush=True)
