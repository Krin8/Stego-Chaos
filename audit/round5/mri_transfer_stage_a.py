from common import *
import time
from sklearn.cluster import KMeans
from types import SimpleNamespace
from functools import lru_cache
import common
reuse(MRI/'common.py',['select_n2','predict']);select_n2=common.select_n2;predict=common.predict
R=guard(labels=False);D=OUT/'phaseB';confirm=read(D/'confirmation_results.json');assert confirm['passed'];selected=confirm['selected'];variants=['B12',selected]
seq,mode=sys.argv[1:3];assert (seq,mode) in [('T1DUAL','original'),('T2SPIR','original'),('T2SPIR','repaired')]
dest=D/'mri'/seq/mode;dest.mkdir(parents=True);started=now();timer=time.monotonic()
base=MRI/seq if mode=='original' else MRI/'round3'/seq/'repair_full_body/data';rr=read(base/'records.json');geom=np.load(base/'geometry.npy',mmap_mode='r');xy=np.load(base/'centres_xy.npy',mmap_mode='r');normalizer=normalize if mode=='original' else normalize_repaired
@lru_cache(maxsize=12)
def plane(i):return normalizer(rr[i]['dicom'])[0]
import wandb
from modules import BiomedCLIPFeaturizer
net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False);trunk=net.model;cache={};hooks=[]
for name in variants:
 if name.startswith('B'):hooks.append(trunk.blocks[int(name[1:])-1].register_forward_hook(lambda m,a,o,key=name:cache.__setitem__(key,o)))
if selected=='V12':hooks.append(trunk.blocks[-1].register_forward_pre_hook(lambda m,a:cache.__setitem__('V12',m.attn.proj(m.attn.qkv(m.norm1(a[0])).chunk(3,dim=-1)[2]))))
features={v:np.lib.format.open_memmap(dest/(v+'_features.npy'),mode='w+',dtype=np.float16,shape=(len(rr),784,768)) for v in variants}
for start in range(0,len(rr),8):
 ids=list(range(start,min(start+8,len(rr))));inp=torch.stack([image_tensor(crop_image(plane(i),rr[i]['box']),448) for i in ids])
 with torch.inference_mode():
  trunk.forward_features(inp)
  for v in variants:features[v][start:start+len(ids)]=F.normalize(trunk.norm(cache[v])[:,1:],dim=-1).cpu().numpy()
for f in features.values():f.flush()
# MRI text embeddings from original sealed sequence use the declared prompts.
texts=np.load(MRI/seq/'text_embeddings.npy');objects=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air'];embed_cache={}
for variant in variants:
 folder=dest/variant;folder.mkdir();feat=features[variant];sample=np.concatenate([np.asarray(feat[i],np.float32)[geom[i,:,0]>0] if mode=='repaired' else np.asarray(feat[i],np.float32) for i in range(len(rr))]);km=KMeans(n_clusters=8,random_state=0,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd').fit(sample);centers=km.cluster_centers_;count=len(sample);del sample
 sums=np.zeros((8,3),np.float64);near=[[] for _ in range(8)];gaps=[];grids=np.empty((len(rr),28,28),np.uint8)
 for i,r in enumerate(rr):
  d=distances(np.asarray(feat[i],np.float32),centers);a=d.argmin(1);grids[i]=a.reshape(28,28);body=np.flatnonzero(geom[i,:,0]>0);eligible=body if mode=='repaired' else np.arange(784);two=np.partition(d[eligible],1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0])
  for c in range(8):
   use=body[a[body]==c];area=geom[i,use,0].astype(np.float64);sums[c,0]+=area.sum();sums[c,1:]+=(geom[i,use,1:]*area[:,None]).sum(0);order=body[np.lexsort((body,d[body,c]))[:200]];near[c]=sorted(near[c]+[(float(d[t,c]),i,int(t)) for t in order])[:200]
 temp=max(1e-6,float(np.median(np.concatenate(gaps)))/np.log(4));n2,stats=select_n2(sums);keys=sorted({(i,t) for nn in near for _,i,t in nn});missing=[k for k in keys if k not in embed_cache]
 for start in range(0,len(missing),16):
  ks=missing[start:start+16];inputs=[]
  for i,t in ks:
   cx,cy=xy[i,t];inputs.append(image_tensor(crop_image(plane(i),[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112]),224))
  with torch.inference_mode():e=net.full_model.encode_image(torch.stack(inputs),normalize=True).cpu().numpy()
  for k,v in zip(ks,e):embed_cache[k]=v
 avg=np.stack([np.stack([embed_cache[(i,t)] for _,i,t in nn]).mean(0) for nn in near]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12);cos=avg@texts.T;sd=cos.std(0,keepdims=True);z=np.divide(cos-cos.mean(0,keepdims=True),sd,out=np.zeros_like(cos),where=sd>0);n1={o:int(z[:,objects.index(o)].argmax()) for o in ['liver','spleen','kidney']};n3={o:n1[o] if n1[o]==n2[o] else None for o in n1}
 np.save(folder/'centers.npy',centers);np.save(folder/'raw_clusters.npy',grids);dump(folder/'fit.json',dict(variant=variant,sequence=seq,mode=mode,k=8,seed=0,fit_patients=sorted({r['patient_id'] for r in rr},key=int),fit_tokens=count,temperature=temp,N1=n1,N2=n2,N3=n3,stats=stats,cosines=cos.tolist(),zscores=z.tolist(),nearest=near))
 arrays={(rule,kind):np.lib.format.open_memmap(folder/(rule+'_'+kind+'.npy'),mode='w+',dtype=np.uint8,shape=(len(rr),4,12800)) for rule in ['N1','N3'] for kind in ['hard','soft_f1']}
 for i,r in enumerate(rr):
  im=plane(i)
  for rule,names in [('N1',n1),('N3',n3)]:
   predictions=predict(np.asarray(feat[i],np.float32),im,r,centers,temp,names)[1]
   for kind in ['hard','soft_f1']:
    pad=np.zeros((4,320,320),np.uint8);pad[:,:im.shape[0],:im.shape[1]]=predictions[kind];arrays[rule,kind][i]=np.packbits(pad.reshape(4,-1),axis=1)
 for a in arrays.values():a.flush()
 print('MRI_PREDICTED',seq,mode,variant,n3,flush=True)
dump(dest/'records.json',rr);dump(dest/'ledger.json',R);files={str(p.relative_to(dest)):sha(p) for p in dest.rglob('*') if p.is_file()};dump(dest/'manifest.json',dict(started=started,sealed=now(),labels_read=False,files=files,script_sha256=sha(__file__),declaration_sha256=sha(OUT/'DECLARED.md'),seconds=time.monotonic()-timer))
