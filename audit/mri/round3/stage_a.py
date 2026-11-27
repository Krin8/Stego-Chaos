from mask_rule import *
import argparse,time,shutil
from functools import lru_cache
R=guard('A');a=argparse.ArgumentParser();a.add_argument('sequence',choices=['T1DUAL','T2SPIR']);a.add_argument('arm',choices=['original_crop_all','original_crop_body','full_frame_all','full_frame_body','repair_full_body']);args=a.parse_args();seq,arm=args.sequence,args.arm
assert arm!='repair_full_body' or seq=='T2SPIR'
start=time.monotonic();dest=OUT/seq/arm;dest.mkdir(parents=True,exist_ok=False)
script_hashes={n:sha(OUT/n) for n in ['helpers.py','mask_rule.py','stage_a.py']};deps={};model=None
from src2.backbone import load_backbone,tokens
from src2.utils import load_config
cfg=load_config(ROOT/'src2/configs/pipeline.yaml')
def dependency(path):deps[str(path)]=sha(path)
def get_model():
 global model
 if model is None:model=load_backbone(cfg)
 return model
repair=arm=='repair_full_body';bodyfit=arm.endswith('_body');full=arm.startswith('full_') or repair
normalizer=normalize_repaired if repair else p.normalize
base=BASE/'round2'/seq if full else BASE/seq
if repair:
 decision=read(OUT/'MASK_DECISION.json');assert decision['rule_sha256']==sha(OUT/'mask_rule.py');dependency(OUT/'MASK_DECISION.json')
 records=[r for r in read(BASE/'image_records.json') if r['modality']==seq];data=dest/'data';data.mkdir();feat=np.lib.format.open_memmap(data/'features.npy',mode='w+',dtype=np.float32,shape=(len(records),784,768));gg=[];xx=[];updated=[]
 for i in range(0,len(records),8):
  inputs=[]
  for r in records[i:i+8]:
   im,body,_,flags=normalizer(r['dicom']);assert im.shape[0]==im.shape[1];box=[0,0,im.shape[0]];geom,xy,bbox=p.geometry(body,box);gg.append(geom);xx.append(xy);updated.append(dict(r,box=box,flags=flags,body_bbox=bbox));inputs.append(p.image_tensor(im,448))
  with torch.inference_mode():feat[i:i+len(inputs)]=tokens(get_model(),torch.stack(inputs)).permute(0,2,3,1).reshape(len(inputs),784,768).numpy()
  if i%80==0:print('FEATURES',seq,arm,i,len(records),round(time.monotonic()-start,1),flush=True)
 feat.flush();np.save(data/'geometry.npy',np.stack(gg));np.save(data/'centres_xy.npy',np.stack(xx));dump(data/'records.json',updated);records=updated
else:
 data=base;records=read(data/'records.json');feat=np.load(data/'features.npy',mmap_mode='r')
for n in ['features.npy','geometry.npy','centres_xy.npy','records.json']:dependency(data/n)
geom=np.load(data/'geometry.npy',mmap_mode='r');xy=np.load(data/'centres_xy.npy',mmap_mode='r');dump(dest/'inputs.json',dict(sequence=seq,arm=arm,data=str(data),records=len(records),feature_shape=list(feat.shape),feature_sha256=deps[str(data/'features.npy')],repair=repair,bodyfit=bodyfit,fullframe=full))
reuse=arm in ['original_crop_all','full_frame_body'];fits={};unique=set()
from sklearn.cluster import KMeans
for k in [8,16]:
 for seed in [0,1,2]:
  key=f'k{k}_s{seed}';folder=dest/key;folder.mkdir();t0=time.monotonic()
  if reuse:
   old=base/f'transductive_k{k}_s{seed}'
   for n in ['fit.json','centers.npy','raw_clusters.npy','naming.json']:dependency(old/n);shutil.copyfile(old/n,folder/n)
   meta=read(folder/'fit.json');fits[key]=meta;print('REUSED',seq,arm,key,flush=True);continue
  x=np.concatenate([np.asarray(feat[i])[geom[i,:,0]>0] if bodyfit else np.asarray(feat[i]) for i in range(len(records))],axis=0).astype(np.float32)
  count=len(x);km=KMeans(n_clusters=k,random_state=seed,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',copy_x=False).fit(x);centers=km.cluster_centers_.copy();del x;np.save(folder/'centers.npy',centers)
  sums=np.zeros((k,3),np.float64);nearest=[[] for _ in range(k)];gaps=[];grids=np.empty((len(records),28,28),np.uint8)
  for i in range(len(records)):
   d=p.distances(feat[i],centers);assignment=d.argmin(1);grids[i]=assignment.reshape(28,28);body=np.flatnonzero(geom[i,:,0]>0);eligible=body if bodyfit else np.arange(784);two=np.partition(d[eligible],1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0])
   for c in range(k):
    use=np.flatnonzero((assignment==c)&(geom[i,:,0]>0));area=geom[i,use,0].astype(np.float64);sums[c,0]+=area.sum();sums[c,1:]+=(geom[i,use,1:]*area[:,None]).sum(0);nearest[c]=sorted(nearest[c]+[(float(d[t,c]),i,int(t)) for t in body])[:200]
  temp=max(1e-6,float(np.median(np.concatenate(gaps)))/np.log(4));np.save(folder/'raw_clusters.npy',grids);n2,stats=p.select_n2(sums)
  assert all(len(v)==200 for v in nearest)
  meta=dict(sequence=seq,arm=arm,k=k,seed=seed,fit_samples=len(records),fit_tokens=count,fit_patients=sorted({r['patient_id'] for r in records},key=int),temperature=temp,iterations=int(km.n_iter_),inertia=float(km.inertia_),fit_seconds=time.monotonic()-t0,N2=n2,N2_stats=stats,nearest=nearest)
  dump(folder/'fit.json',meta);fits[key]=meta
  for near in nearest:unique.update((v[1],v[2]) for v in near)
  print('FITTED',seq,arm,key,'seconds',round(time.monotonic()-t0,1),flush=True)
@lru_cache(maxsize=12)
def plane(i):return normalizer(records[i]['dicom'])[0]
if not reuse:
 keys=sorted(unique);emb=np.empty((len(keys),512),np.float32);existing={};oldemb=None
 if not repair:
  oldkeys=read(base/'n1_keys.json');existing={tuple(v):i for i,v in enumerate(oldkeys)};oldemb=np.load(base/'n1_crop_embeddings.npy',mmap_mode='r');text=np.load(base/'text_embeddings.npy')
  for n in ['n1_keys.json','n1_crop_embeddings.npy','text_embeddings.npy']:dependency(base/n)
 else:
  from open_clip.tokenizer import HFTokenizer
  spec=read(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json');tok=HFTokenizer(spec['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
  prompts=[f'an axial T2-weighted fat-suppressed MRI image of the abdomen showing the {o}' for o in p.OBJECTS]
  with torch.inference_mode():text=get_model().encode_text(tok(prompts),normalize=True).cpu().numpy()
 missing=[]
 for j,key in enumerate(keys):
  if key in existing:emb[j]=oldemb[existing[key]]
  else:missing.append(j)
 print('N1_NEW',seq,arm,len(missing),'reused',len(keys)-len(missing),flush=True)
 for offset in range(0,len(missing),16):
  js=missing[offset:offset+16];inputs=[]
  for j in js:
   i,t=keys[j];cx,cy=xy[i,t];box=[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112];inputs.append(p.image_tensor(p.crop_image(plane(i),box),224))
  with torch.inference_mode():emb[js]=get_model().encode_image(torch.stack(inputs),normalize=True).cpu().numpy()
  if offset%512==0:print('N1_PROGRESS',seq,arm,offset,len(missing),flush=True)
 np.save(dest/'n1_crop_embeddings.npy',emb);np.save(dest/'text_embeddings.npy',text);dump(dest/'n1_keys.json',keys);lookup={tuple(key):j for j,key in enumerate(keys)}
 for key,meta in fits.items():
  avg=np.stack([emb[[lookup[(v[1],v[2])] for v in near]].mean(0) for near in meta['nearest']]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12);cosine=avg@text.T;std=cosine.std(0,keepdims=True);z=np.divide(cosine-cosine.mean(0,keepdims=True),std,out=np.zeros_like(cosine),where=std>0);n1={o:int(z[:,p.OBJECTS.index(o)].argmax()) for o in ['liver','spleen','kidney']};n2=meta['N2'];n3={o:n1[o] if n1[o]==n2[o] else None for o in n1};dump(dest/key/'naming.json',dict(N1=n1,N2=n2,N3=n3,cosine=cosine.tolist(),z_scores=z.tolist()))
# Compute exactly the existing predict helper once per distinct naming dictionary.
for key,meta in fits.items():
 folder=dest/key;n=read(folder/'naming.json');centers=np.load(folder/'centers.npy');arrays={(rule,kind):np.lib.format.open_memmap(folder/f'{rule}_{kind}_packed.npy',mode='w+',dtype=np.uint8,shape=(len(records),4,12800)) for rule in ['N1','N2','N3'] for kind in ['hard','soft_f1']}
 for i,r in enumerate(records):
  im=plane(i);done={}
  for rule in ['N1','N2','N3']:
   ident=tuple(n[rule][o] for o in ['liver','spleen','kidney'])
   if ident not in done:done[ident]=p.predict(feat[i],im,r,centers,meta['temperature'],n[rule])[1]
   for kind in ['hard','soft_f1']:
    pr=done[ident][kind];padded=np.zeros((4,320,320),np.uint8);padded[:,:im.shape[0],:im.shape[1]]=pr;arrays[(rule,kind)][i]=np.packbits(padded.reshape(4,-1),axis=1)
 for arr in arrays.values():arr.flush()
 dump(folder/'predictions.json',dict(labels_read=False,naming={rule:n[rule] for rule in ['N1','N2','N3']},organs=p.ORGANS,shapes=[r['shape'] for r in records],files={f'{rule}_{kind}':sha(folder/f'{rule}_{kind}_packed.npy') for rule,kind in arrays}))
 print('PREDICTED',seq,arm,key,n['N3'],flush=True)
assert script_hashes=={n:sha(OUT/n) for n in script_hashes}
dump(dest/'stageA_ledger.json',dict(timestamp=stamp(),reads=sorted(R),seconds=time.monotonic()-start,labels_read=False));outputs={str(f.relative_to(OUT)):sha(f) for f in sorted(dest.rglob('*')) if f.is_file()};dump(dest/'stageA_seal.json',dict(timestamp=stamp(),outputs=outputs,dependencies=deps,scripts=script_hashes,declaration_sha256=sha(OUT/'DECLARED.md')));print('SEALED',seq,arm,flush=True)
