from v31_amended import *
RUN=OUT/'amended';RUN.mkdir()
import time
from sklearn.model_selection import KFold
from scipy.optimize import linear_sum_assignment
R=guard(False);started=now();assert sha(OUT/'DECLARED.md')==read(OUT/'MANIFEST.json')['declaration_sha256']
am=read(OUT/'AMENDMENT_MANIFEST.json');assert sha(OUT/'DECLARED_AMENDMENT.md')==am['amendment_sha256'];assert sha(OUT/'AMENDED_FOLDS.json')==am['folds_sha256']
r5=ROOT/'audit/round5';r6=ROOT/'audit/round6_mri';r7=ROOT/'audit/round7'
verified={}
for folder,name,expected in [(r5,'round5_manifest.json','db42ffb2c59d4a9b12d38e99be8cfacdb8971b13561394252b6364d940cdee3d'),(r6,'FINAL_MANIFEST.json','be5f106ceb285d48cec06f7596fd1a2c734c4fe7037923e9edf4f87fa37b6753'),(r7,'FINAL_MANIFEST.json','8802a8e14933994c33cc1dfbb1e1ae1cc1b7a510167223d50ba614e3e5f9fa15')]:
 assert sha(folder/name)==expected;verified[str(folder/name)]=expected
verified.update(verify_from_manifest(r7,'FINAL_MANIFEST.json',['records.json','CT_224/V12_features.npy']+[f'CT_{res}/k8_s{s}/{n}' for res in [224,448] for s in range(3) for n in ['centers.npy','fit.json']]))
verified.update(verify_from_manifest(r5,'round5_manifest.json',['phaseB/V12_features.npy']+[f'phaseB/mri/{seq}/{mode}/V12_features.npy' for seq,mode in [('T1DUAL','original'),('T2SPIR','repaired')]]))
verified.update(verify_from_manifest(r6,'FINAL_MANIFEST.json',[f'{s}/records.json' for s in ['T1DUAL','T2SPIR']]))
weights=ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin';assert sha(weights)=='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be';verified[str(weights)]=sha(weights)
km=[]
for res in [224,448]:
 centers=[]
 for seed in range(3):
  p=r7/f'CT_{res}/k8_s{seed}/centers.npy';c=np.load(p);centers.append(c);fit=read(p.parent/'fit.json');km.append(dict(resolution=res,seed=seed,path=str(p),sha256=sha(p),shape=list(c.shape),fit_metadata=fit))
 for a in range(3):
  for b in range(a+1,3):
   ds=((centers[a][:,None].astype(float)-centers[b][None].astype(float))**2).sum(-1);ii,jj=linear_sum_assignment(ds);km.append(dict(resolution=res,pair=[a,b],array_equal=bool(np.array_equal(centers[a],centers[b])),matched_centroid_mean_l2=float(np.sqrt(ds[ii,jj]).mean()),matched_centroid_max_l2=float(np.sqrt(ds[ii,jj]).max())))
dump(RUN/'KMEANS_CHECK.json',km)
r8=ROOT/'audit/round8';assert sha(r8/'FINAL_MANIFEST.json')=='1ce6d94477310a43b13a710bdad365205111c296f4cac2f46849fe5c8db16cfd'
verified[str(r8/'FINAL_MANIFEST.json')]=sha(r8/'FINAL_MANIFEST.json');reference_index={}
for seq,res in [('T1DUAL',448),('T2SPIR',448),('CT',224),('CT',448)]:
 ixpath=r8/('CT/'+str(res)+'/index.json' if seq=='CT' else seq+'/index_final.json')
 assert sha(ixpath)==read(r8/'FINAL_MANIFEST.json')['files'][str(ixpath.relative_to(r8))];verified[str(ixpath)]=sha(ixpath)
 ix=read(ixpath);reference_index[f'{seq}_{res}']={a:ix[a] for a in ['V3-base','V3-shift']}
 for d in reference_index[f'{seq}_{res}'].values():
  for k in ['path','hard','soft_f1']:
   if k not in d:continue
   p=Path(d[k]);folder=r8 if p.is_relative_to(r8) else r6;manifest=read(folder/'FINAL_MANIFEST.json');expected=manifest['files'][str(p.relative_to(folder))];assert sha(p)==expected;verified[str(p)]=expected
dump(RUN/'REFERENCES.json',reference_index)
model=Model();folds={};groups={};times={}
for seq,res in [('T1DUAL',448),('T2SPIR',448),('CT',224),('CT',448)]:
 group=f'{seq}_{res}';dest=RUN/group;dest.mkdir();rr=read(r7/'records.json' if seq=='CT' else r6/seq/'records.json');dump(dest/'records.json',rr)
 patient=lambda r:str(r.get('patient_id',r.get('patient')))
 pids=sorted({patient(r) for r in rr},key=int);assert len(pids)==20
 if seq not in folds:folds[seq]=[dict(fold=j+1,train=[pids[i] for i in tr],test=[pids[i] for i in te]) for j,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=20261015).split(pids))]
 path=(r7/'CT_224/V12_features.npy' if res==224 else r5/'phaseB/V12_features.npy') if seq=='CT' else r5/f'phaseB/mri/{seq}/{"original" if seq=="T1DUAL" else "repaired"}/V12_features.npy'
 feat=np.load(path,mmap_mode='r');g=res//16;size=512 if seq=='CT' else 320
 arms={f'{mode}_s{s:g}_t{t:g}':(s,t,mode=='shift') for mode in ['base','shift'] for s in [.5,1.,2.] for t in [.4,.5,.6]}
 arrays={a:np.lib.format.open_memmap(dest/(a+'.npy'),mode='w+',dtype=np.uint8,shape=(len(rr),2,4,size*size//8)) for a in arms}
 probsout=np.lib.format.open_memmap(dest/'ensemble_probabilities.npy',mode='w+',dtype=np.float16,shape=(len(rr),g,g,15))
 np.save(dest/'ensemble_text.npy',model.text(seq).numpy());tick=time.monotonic()
 for start in range(0,len(rr),8):
  ids=list(range(start,min(start+8,len(rr))));ims=[]
  for i in ids:
   if seq=='CT':
    with Image.open(rr[i]['image']) as im:ims.append(np.array(im,np.float32)/65535.)
   else:ims.append((normalize if seq=='T1DUAL' else normalize_repaired)(rr[i]['dicom'])[0])
  f=np.asarray(feat[ids],np.float32);ps={s:model.probability(f,seq,scale_factor=s).reshape(len(ids),g,g,15) for s in [.5,1.,2.]};probsout[ids]=ps[1.]
  inp=torch.stack([image_tensor(crop_image(im,rr[i]['box']),res) for im,i in zip(ims,ids)]);shift=model.shifted_grid(inp,ps,seq)
  for j,i in enumerate(ids):
   for a,(s,t,sh) in arms.items():arrays[a][i]=pack(predict(shift[s][j] if sh else ps[s][j],ims[j],rr[i],seq,res,sh,t),size)
  if start%80==0:print(group,start,len(rr),'seconds',round(time.monotonic()-tick,1),flush=True)
 for a in arrays.values():a.flush()
 probsout.flush();times[group]=time.monotonic()-tick
 index={a:dict(path=str(dest/(a+'.npy')),scale_multiplier=s,threshold=t,shifted=sh) for a,(s,t,sh) in arms.items()};dump(dest/'index.json',index)
 groups[group]=dict(sequence=seq,resolution=res,size=size,slices=len(rr),patients=pids)
 print('COMPLETE',group,times[group],flush=True)
assert folds==read(OUT/'AMENDED_FOLDS.json')
dump(RUN/'FOLDS.json',folds);dump(RUN/'GROUPS.json',groups);dump(RUN/'stageA_checks.json',dict(verified=verified,timing_seconds=times,logit_scale=model.scale,reused_functions=PROVENANCE,text_ensemble=['base','P1','P2','P3']))
dump(RUN/'stageA_ledger.json',dict(started=started,finished=now(),reads=R,labels_read=False));print('STAGE_A_COMPLETE',flush=True)
