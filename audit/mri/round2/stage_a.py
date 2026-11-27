"""Image-only features, fits, naming and predictions. Never opens labels."""
from full_helpers import *
import argparse,time
from sklearn.cluster import KMeans
from src2.backbone import load_backbone,tokens
from src2.utils import load_config
p=argparse.ArgumentParser();p.add_argument('sequence',choices=['T1DUAL','T2SPIR']);a=p.parse_args();seq=a.sequence
READS,BLOCKED=guard('A');start=time.monotonic();dest=OUT/seq;dest.mkdir(exist_ok=True)
protocol=read(OUT/'PROTOCOL.json');script_hashes=source_hashes()
rr=[r for r in read(OUT/'image_records.json') if r['modality']==seq]
features_path=dest/'features.npy';model=None
cfg=load_config(ROOT/'src2/configs/pipeline.yaml')
def get_model():
 global model
 if model is None:model=load_backbone(cfg)
 return model
if not (dest/'features.json').exists():
 feat=np.lib.format.open_memmap(features_path,mode='w+',dtype=np.float32,shape=(len(rr),784,768));geoms=[];xys=[];records=[];t0=time.monotonic()
 for start_i in range(0,len(rr),8):
  batch=[]
  for r in rr[start_i:start_i+8]:
   im,body,box,flags=normalize(r['dicom']);geom,xy,bbox=geometry(body,box);geoms.append(geom);xys.append(xy)
   records.append(dict(r,box=box,body_bbox=bbox,flags=flags));batch.append(image_tensor(crop_image(im,box),448))
  with torch.inference_mode():f=tokens(get_model(),torch.stack(batch)).permute(0,2,3,1).reshape(len(batch),784,768).numpy()
  feat[start_i:start_i+len(batch)]=f
  if start_i%80==0:print('FEATURES',seq,start_i,len(rr),'seconds',round(time.monotonic()-t0,1),flush=True)
 feat.flush();np.save(dest/'geometry.npy',np.stack(geoms));np.save(dest/'centres_xy.npy',np.stack(xys));dump(dest/'records.json',records)
 dump(dest/'features.json',dict(shape=list(feat.shape),sha256=sha(features_path),seconds=time.monotonic()-t0,backbone_sha256=cfg['preprocessing']['backbone_sha256'],constant_slices=sum(r['flags']['constant'] for r in records),empty_body_slices=sum(r['flags']['empty_body'] for r in records)))
else:
 records=read(dest/'records.json');feat=np.load(features_path,mmap_mode='r')
geom=np.load(dest/'geometry.npy',mmap_mode='r');xy=np.load(dest/'centres_xy.npy',mmap_mode='r');fits={};unique=set()
for scope in ('transductive',):
 ids=[i for i,r in enumerate(records) if scope=='transductive' or r['split']=='train'];ids_set=set(ids)
 for k in (8,16,32):
  for seed in (0,1,2):
   key=f'{scope}_k{k}_s{seed}';folder=dest/key;folder.mkdir(exist_ok=True)
   if (folder/'fit.json').exists():
    meta=read(folder/'fit.json');fits[key]=meta
    if k!=5:
     for near in meta['nearest']:unique.update((v[1],v[2]) for v in near)
    continue
   t0=time.monotonic();print('FIT_START',seq,key,len(ids),flush=True)
   x=np.concatenate([np.asarray(feat[i])[geom[i,:,0]>0] for i in ids],axis=0).astype(np.float32)
   fit_token_count=len(x)
   km=KMeans(n_clusters=k,random_state=seed,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',copy_x=False).fit(x)
   centers=km.cluster_centers_.copy();del x;np.save(folder/'centers.npy',centers)
   sums=np.zeros((k,3),np.float64);nearest=[[] for _ in range(k)];gaps=[];grids=np.empty((len(rr),28,28),np.uint8)
   for i in range(len(records)):
    d=distances(feat[i],centers);assignment=d.argmin(1);grids[i]=assignment.reshape(28,28)
    if i not in ids_set:continue
    eligible=np.flatnonzero(geom[i,:,0]>0);two=np.partition(d[eligible],1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0])
    if k==5:continue
    body=np.flatnonzero(geom[i,:,0]>0)
    for c in range(k):
     use=np.flatnonzero((assignment==c)&(geom[i,:,0]>0));area=geom[i,use,0].astype(np.float64)
     sums[c,0]+=area.sum();sums[c,1:]+=(geom[i,use,1:]*area[:,None]).sum(0)
     nearest[c]=sorted(nearest[c]+[(float(d[t,c]),i,int(t)) for t in body])[:200]
   temp=max(1e-6,float(np.median(np.concatenate(gaps)))/np.log(4));np.save(folder/'raw_clusters.npy',grids)
   meta=dict(key=key,sequence=seq,scope=scope,k=k,seed=seed,fit_samples=len(ids),fit_tokens=fit_token_count,fit_patients=sorted({records[i]['patient_id'] for i in ids},key=int),temperature=temp,iterations=int(km.n_iter_),inertia=float(km.inertia_),fit_seconds=time.monotonic()-t0,centers_sha256=sha(folder/'centers.npy'),feature_sha256=read(dest/'features.json')['sha256'])
   if k!=5:
    assert all(len(v)==200 for v in nearest),'Need 200 body patches per centre'
    n2,stats=select_n2(sums);meta.update(N2=n2,N2_stats=stats,nearest=nearest)
    for near in nearest:unique.update((v[1],v[2]) for v in near)
   dump(folder/'fit.json',meta);fits[key]=meta;print('FIT_DONE',seq,key,'seconds',round(meta['fit_seconds'],1),flush=True)
# Embed each unique representative crop once across all declared fits.
keys=sorted(unique);embedding_path=dest/'n1_crop_embeddings.npy'
if not (dest/'n1_embeddings.json').exists():
 from open_clip.tokenizer import HFTokenizer
 spec=read(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json')
 tok=HFTokenizer(spec['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
 modality='T1-weighted in-phase' if seq=='T1DUAL' else 'T2-weighted fat-suppressed'
 prompts=[f'an axial {modality} MRI image of the abdomen showing the {o}' for o in OBJECTS]
 with torch.inference_mode():text=get_model().encode_text(tok(prompts),normalize=True).cpu().numpy()
 np.save(dest/'text_embeddings.npy',text);emb=np.lib.format.open_memmap(embedding_path,mode='w+',dtype=np.float32,shape=(len(keys),512))
 from functools import lru_cache
 @lru_cache(maxsize=8)
 def plane(i):return normalize(records[i]['dicom'])[0]
 t0=time.monotonic()
 for j in range(0,len(keys),16):
  inputs=[]
  for i,t in keys[j:j+16]:
   cx,cy=xy[i,t];box=[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112];inputs.append(image_tensor(crop_image(plane(i),box),224))
  # Dense-token extraction modifies patch layout only; trunk handles both grids.
  with torch.inference_mode():emb[j:j+len(inputs)]=get_model().encode_image(torch.stack(inputs),normalize=True).cpu().numpy()
  if j%512==0:print('N1_EMBED',seq,j,len(keys),round(time.monotonic()-t0,1),flush=True)
 emb.flush();dump(dest/'n1_keys.json',keys);dump(dest/'n1_embeddings.json',dict(prompts=prompts,count=len(keys),seconds=time.monotonic()-t0,sha256=sha(embedding_path)))
emb=np.load(embedding_path,mmap_mode='r');text=np.load(dest/'text_embeddings.npy');lookup={tuple(key):j for j,key in enumerate(read(dest/'n1_keys.json'))}
for key,meta in fits.items():
 folder=dest/key
 if meta['k']==5:continue
 if not (folder/'naming.json').exists():
  avg=np.stack([emb[[lookup[(v[1],v[2])] for v in near]].mean(0) for near in meta['nearest']]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12)
  cosine=avg@text.T;std=cosine.std(0,keepdims=True);z=np.divide(cosine-cosine.mean(0,keepdims=True),std,out=np.zeros_like(cosine),where=std>0)
  n1={organ:int(z[:,OBJECTS.index(organ)].argmax()) for organ in ('liver','spleen','kidney')};n2=meta['N2'];n3={organ:n1[organ] if n1[organ]==n2[organ] else None for organ in n1}
  dump(folder/'naming.json',dict(N1=n1,N2=n2,N3=n3,cosine=cosine.tolist(),z_scores=z.tolist(),cluster_top_prompt=[OBJECTS[int(row.argmax())] for row in z],z_margin={o:float(np.diff(np.sort(z[:,OBJECTS.index(o)])[-2:])[0]) for o in n1}))
 naming=read(folder/'naming.json')
 if (folder/'predictions.json').exists():continue
 indices=list(range(len(records))) if meta['scope']=='transductive' else [i for i,r in enumerate(records) if r['split']=='val']
 centers=np.load(folder/'centers.npy');arrays={kind:np.lib.format.open_memmap(folder/f'{kind}_packed.npy',mode='w+',dtype=np.uint8,shape=(len(indices),4,12800)) for kind in ('hard','soft_f1','hard_f1')}
 for j,i in enumerate(indices):
  r=records[i];im=normalize(r['dicom'])[0];raw,preds=predict(feat[i],im,r,centers,meta['temperature'],naming['N3'])
  for kind,pr in preds.items():
   padded=np.zeros((4,320,320),np.uint8);padded[:,:im.shape[0],:im.shape[1]]=pr;arrays[kind][j]=np.packbits(padded.reshape(4,-1),axis=1)
 for arr in arrays.values():arr.flush()
 dump(folder/'predictions.json',dict(indices=indices,shapes=[records[i]['shape'] for i in indices],organs=ORGANS,packed_shape=[4,320,320],bitorder='big',naming= naming['N3'],files={kind:sha(folder/f'{kind}_packed.npy') for kind in arrays},labels_read=False))
 print('PREDICTED',seq,key,naming['N3'],flush=True)
# Multi-cluster arm uses the same frozen centres, features and N3 gate.
for key,meta in fits.items():
 if meta['k'] not in (16,32):continue
 folder=dest/key;naming=read(folder/'naming.json');subsets=multi_subsets(meta,naming)
 dump(folder/'multi_naming.json',dict(subsets=subsets,counts={o:len(v) for o,v in subsets.items()},N3=naming['N3'],rule='N3 gate; z>=0.5*top; original N2 region',labels_read=False))
 centers=np.load(folder/'centers.npy');arrays={kind:np.lib.format.open_memmap(folder/f'multi_{kind}_packed.npy',mode='w+',dtype=np.uint8,shape=(len(records),4,12800)) for kind in ('hard','soft_f1')}
 for j,r in enumerate(records):
  im=normalize(r['dicom'])[0];preds=predict_multi(feat[j],im,r,centers,meta['temperature'],subsets)
  for kind,pr in preds.items():
   padded=np.zeros((4,320,320),np.uint8);padded[:,:im.shape[0],:im.shape[1]]=pr;arrays[kind][j]=np.packbits(padded.reshape(4,-1),axis=1)
 for arr in arrays.values():arr.flush()
 dump(folder/'multi_predictions.json',dict(indices=list(range(len(records))),shapes=[r['shape'] for r in records],organs=ORGANS,files={kind:sha(folder/f'multi_{kind}_packed.npy') for kind in arrays},labels_read=False))
 print('MULTI_PREDICTED',seq,key,subsets,flush=True)
# Each sequence seal checks that source files did not change while running.
assert script_hashes==source_hashes(),'Script changed during Stage A'
dump(dest/'stageA_ledger.json',dict(stage='A',timestamp=stamp(),reads=sorted(READS),blocked=BLOCKED,seconds=time.monotonic()-start))
outputs={str(p.relative_to(OUT)):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
dump(dest/'stageA_seal.json',dict(timestamp=stamp(),sequence=seq,protocol_sha256=sha(OUT/'PROTOCOL.json'),scripts=script_hashes,outputs=outputs,labels_read=False))
print('SEALED',seq,sha(dest/'stageA_seal.json'),flush=True)
