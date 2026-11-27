"""Fold-local frozen medoid prototypes. Image-only; no scoring entry point."""
from v31_amended import *
from functools import lru_cache
from sklearn.cluster import KMeans
import time,textwrap,gc
import prototype_helpers as ph
import refinement_helpers as rh
access=guard(False);started=now();audit=ROOT/'audit';naming=audit/'naming'
assert sha(OUT/'DECLARED.md')=='750a2d55801c5d0e389a8bd422c0e3d494380df5f86a470676390c904ad271e6'
assert sha(OUT/'DECLARED_AMENDMENT.md')=='e454ccb304c519c16d76e34e30d75e604e26b3b514de29d2e148dae678e70a22'
assert read(OUT/'STAGE_A_RESUME_AUTHORIZATION.json')['stage_b_authorized'] is False
auth={};imagehashes={}
def verify(p,h):
 assert not p.stat().st_flags&0x40000000,('online-only',str(p))
 v=sha(p);assert v==h,(str(p),v,h);auth[str(p)]=v;return p
nm=read(verify(naming/'stageA_manifest.json',(naming/'stageA_manifest.sha256').read_text().split()[0]))
def named(n):return verify(naming/n,nm['output_sha256'][n])
rr=read(named('image_records.json'));geom=np.load(named('body_patch_geometry.npy'),mmap_mode='r');xy=np.load(named('patch_centres_xy.npy'),mmap_mode='r')
sm=read(audit/'round9/STAGE_A_SEAL_AMENDED.json')
foldfile=verify(audit/'round9/AMENDED_FOLDS.json',sm['files']['AMENDED_FOLDS.json']);folds=read(foldfile)['CT']
assert len(rr)==2341 and len(geom)==len(rr)==len(xy)
oldaccess=read(audit/'round12/predictions/access.json')
expected={str(Path(k).resolve()):h for key in ['expected_inputs','images'] for k,h in oldaccess[key].items()}
features={}
for source,rel in [('B12','improve/B2_448_features.npy'),('V12','round5/phaseB/V12_features.npy')]:
 p=audit/rel;features[source]=np.load(verify(p,expected[str(p.resolve())]),mmap_mode='r')
 assert features[source].shape==(2341,784,768)
verify(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin',expected[str((ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin').resolve())])
seven=audit/'round7';man=read(seven/'FINAL_MANIFEST.json')
texts=torch.from_numpy(np.load(verify(seven/'text_embeddings.npy',man['files']['text_embeddings.npy'])))
model=Model();net=model.net
assert not net.training and all(not p.requires_grad for p in net.parameters())
@lru_cache(maxsize=16)
def plane(i):
 p=Path(rr[i]['image'])
 if str(p) not in imagehashes:imagehashes[str(p)]=sha(verify(p,expected[str(p.resolve())]))
 with Image.open(p) as im:return np.array(im,np.float32)/65535.
def token(i,feat):
 # E0: channel-wise L2 normalization of the frozen 768-D vectors.
 x=torch.from_numpy(np.asarray(feat[i],np.float32).copy()).reshape(28,28,768).permute(2,0,1)[None]
 return F.normalize(x,dim=1)[0].permute(1,2,0).reshape(784,768).numpy()
def save_npz(p,**arrays):
 assert not p.exists(),p
 t=p.with_suffix('.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**arrays)
 os.replace(t,p)
sourcecode=(seven/'stage_a.py').read_text();a=sourcecode.index('  t0=time.monotonic();folder=d/');b=sourcecode.index('  arr=np.lib.format.open_memmap',a)
block=textwrap.dedent(sourcecode[a:b]);auth[str(seven/'stage_a.py')]=sha(seven/'stage_a.py')
thresholds=[.5,.4,.3,.25,.2,.15];dest=OUT/'prototype_predictions';dest.mkdir(exist_ok=True)
allmeta={};fitprovenance=[]
for source,feat in features.items():
 for fold in folds:
  fid=fold['fold'];pats=set(fold['train']);held=set(fold['test']);assert pats.isdisjoint(held) and len(pats)==16 and len(held)==4
  fit=[i for i,r in enumerate(rr) if str(r['patient']) in pats];test=[i for i,r in enumerate(rr) if str(r['patient']) in held]
  assert len(fit)+len(test)==len(rr)
  d=dest/f'P-{source}'/f'fold{fid}';d.mkdir(parents=True,exist_ok=True)
  component=d/'FOLD_SEAL.json'
  if component.exists():
   seal=read(component)
   for n,h in seal['files'].items():assert sha(d/n)==h,(d,n)
   allmeta[f'P-{source}/fold{fid}']=read(d/'readout.json');print('VERIFIED_COMPLETED_FOLD',source,fid,flush=True);continue
  start=time.monotonic();teacher=d/'teacher';teacher.mkdir(exist_ok=True)
  if not (teacher/'k8_s0/fit.json').exists():
   chosen=block if source=='V12' else block.replace('np.asarray(feat[i],np.float32)[geom[i,:,0]>0]','np.asarray(feat[i],np.float32)')
   assert source!='B12' or chosen!=block
   env=dict(globals(),d=teacher,fit=fit,test=test,seed=0,res=448,rr=rr,feat=feat,geom=geom,xy=xy,net=net,texts=texts,embed={},plane=plane)
   print('FIT_START',source,fid,len(fit),now(),flush=True)
   exec(compile(chosen,str(seven/'stage_a.py'),'exec'),env)
   del env;gc.collect()
  f=read(teacher/'k8_s0/fit.json');assert set(f['fit_patient_ids'])==pats
  centers=np.load(teacher/'k8_s0/centers.npy');temp=f['temperature'];ph.temp=temp;k=f['N3']
  print('NAMING',source,fid,'N1',f['N1'],'N2',f['N2'],'N3',k,flush=True)
  sums=np.zeros((9,768),np.float64);ns=np.zeros(9,np.int64);counts=np.zeros(10,np.int64)
  # Only training patients are visited during teacher construction/prototypes.
  cuefile=d/'teacher_cues.npz'
  if (d/'prototype_fit.json').exists():
   pf=read(d/'prototype_fit.json');protos=np.load(d/'prototypes.npy');present=np.asarray(pf['present_classes'],int);liver=pf['liver_index'];counts=np.asarray(pf['cue_counts']);ns=np.asarray(pf['class_image_counts'])
  else:
   cues=np.full((len(fit),28,28),9,np.uint8);maskhashes={}
   if k is not None:
    for j,i in enumerate(fit):
     assert str(rr[i]['patient']) in pats
     im=plane(i);ds=distances(np.asarray(feat[i],np.float32),centers);grid=ds.argmin(1).reshape(28,28)
     w=np.exp(-(ds-ds.min(1,keepdims=True))/temp);w/=w.sum(1,keepdims=True)
     teacher_mask=rh.finish(rh.guided(im,rh.inverse(w[:,k].reshape(28,28),rr[i]['box']))>=.30)
     maskhashes[str(i)]=__import__('hashlib').sha256(np.packbits(teacher_mask).tobytes()).hexdigest()
     lab,n=ndi.label(im>.05,np.ones((3,3),int));assert n
     ar=np.bincount(lab.ravel());ar[0]=0;body=ph.patch(ndi.binary_fill_holes(lab==ar.argmax()),rr[i]['box'])
     cue=np.where(body,np.where(ph.patch(teacher_mask,rr[i]['box']),8,grid),9).astype('B');cues[j]=cue
     counts+=np.bincount(cue.ravel(),minlength=10)
     med,ix=ph.medoids(token(i,feat),cue);sums+=med;ns+=ix>=0
     if j%200==0:print('PROTOTYPES',source,fid,j,'/',len(fit),now(),flush=True)
   else:counts[9]=len(fit)*784
   present=np.flatnonzero(ns>0);protos=(sums[present]/ns[present,None]) if len(present) else np.zeros((0,768),float)
   if len(present):protos=(protos/np.linalg.norm(protos,axis=1,keepdims=True)).astype('f')
   liver=int(np.flatnonzero(present==8)[0]) if 8 in present else None
   np.save(d/'prototypes.npy',protos);save_npz(cuefile,indices=np.asarray(fit),cues=cues)
   pf=dict(fit_indices=fit,fit_patients=sorted(pats,key=int),heldout_patients=sorted(held,key=int),present_classes=present.tolist(),liver_index=liver,cue_counts=counts.tolist(),class_image_counts=ns.tolist(),teacher_mask_sha256=maskhashes,teacher_threshold=.30,temperature=temp,feature_source=source,N1=f['N1'],N2=f['N2'],N3=k,label_opens=0)
   dump(d/'prototype_fit.json',pf)
  masks=d/'predictions';masks.mkdir(exist_ok=True)
  # Both fit and heldout grid predictions are sealed; no selection occurs here.
  for i,r in enumerate(rr):
   p=masks/f'{i:04d}.npz'
   if p.exists():continue
   if liver is None:pred=np.zeros((6,512,512),bool)
   else:
    im=plane(i);pp=ph.soft(token(i,feat),protos)[:,liver].reshape(28,28);field=rh.guided(im,rh.inverse(pp,r['box']))
    pred=np.stack([rh.finish(field>=t) for t in thresholds])
   save_npz(p,bits=np.packbits(pred,axis=-1))
   if i%400==0:print('PREDICT',source,fid,i,'/',len(rr),now(),flush=True)
  meta=dict(source=source,fold=fid,thresholds=thresholds,fit_indices=fit,test_indices=test,fit_patients=sorted(pats,key=int),test_patients=sorted(held,key=int),N1=f['N1'],N2=f['N2'],N3=k,naming_abstained=k is None,liver_prototype_absent=liver is None,temperature=temp,teacher_threshold=.30,seconds=time.monotonic()-start,records=str(naming/'image_records.json'),native_shape=[512,512],packed_shape=[6,512,64],label_opens=0)
  if not (d/'readout.json').exists():dump(d/'readout.json',meta)
  else:meta=read(d/'readout.json')
  dump(component,dict(sealed=now(),files={str(p.relative_to(d)):sha(p) for p in d.rglob('*') if p.is_file() and p!=component},label_opens=0))
  allmeta[f'P-{source}/fold{fid}']=meta
  print('FOLD_SEALED',source,fid,sha(component),now(),flush=True)
  gc.collect()
dump(dest/'groups.json',allmeta)
dump(dest/'access.json',dict(stage='A',started=started,finished=now(),raw_labels=0,reads=access,expected_inputs=auth,images=imagehashes))
dump(OUT/'PROTOTYPE_STAGE_A_SEAL.json',dict(sealed=now(),declaration=sha(OUT/'DECLARED.md'),amendment=sha(OUT/'DECLARED_AMENDMENT.md'),raw_label_opens=0,files={str(p.relative_to(OUT)):sha(p) for p in dest.rglob('*') if p.is_file()}))
print('PROTOTYPE_SEALED',sha(OUT/'PROTOTYPE_STAGE_A_SEAL.json'),flush=True)
