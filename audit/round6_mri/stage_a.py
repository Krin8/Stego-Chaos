from common import *
from types import SimpleNamespace
from functools import lru_cache
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import time
R=guard(labels=False)
seq=sys.argv[1];assert seq in ['T1DUAL','T2SPIR'];dest=OUT/seq;dest.mkdir(exist_ok=True)
started=now();old=ROOT/'audit/round5';mode='original' if seq=='T1DUAL' else 'repaired';source=old/'phaseB/mri'/seq/mode
assert sha(OUT/'DECLARED.md')==read(OUT/'MANIFEST.json')['declaration_sha256']
assert sha(old/'round5_manifest.json')=='db42ffb2c59d4a9b12d38e99be8cfacdb8971b13561394252b6364d940cdee3d'
fm=read(old/'round5_manifest.json');sm=read(source/'manifest.json');verified={}
assert sha(source/'manifest.json')==fm['files'][str((source/'manifest.json').relative_to(old))]
for rel,h in sm['files'].items():
 actual=sha(source/rel);assert actual==h,(rel,actual,h);verified[str(source/rel)]=actual
rr=read(source/'records.json');dump(dest/'records.json',rr)
base=MRI/seq if seq=='T1DUAL' else MRI/'round3'/seq/'repair_full_body/data'
geom=np.load(base/'geometry.npy',mmap_mode='r');xy=np.load(base/'centres_xy.npy',mmap_mode='r')
assert rr==read(base/'records.json')
normalizer=normalize if seq=='T1DUAL' else normalize_repaired
@lru_cache(maxsize=16)
def plane(i):return normalizer(rr[i]['dicom'])[0]
import wandb
from modules import BiomedCLIPFeaturizer
from open_clip.tokenizer import HFTokenizer
net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False)
trunk=net.model;proj=net.full_model.visual.head.proj;assert proj.bias is None
capture={}
trunk.blocks[-1].register_forward_hook(lambda m,a,o:capture.__setitem__('B12',o))
trunk.blocks[-1].register_forward_pre_hook(lambda m,a:capture.__setitem__('V12',m.attn.proj(m.attn.qkv(m.norm1(a[0])).chunk(3,-1)[2])))
spec=read(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json')
tok=HFTokenizer(spec['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
words=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air'];short=['liver','spleen','kidney','background','bone','fat'];phrase='T1-weighted in-phase' if seq=='T1DUAL' else 'T2-weighted fat-suppressed'
with torch.inference_mode():
 texts={k:net.full_model.encode_text(tok([f'an axial {phrase} MRI image of the abdomen showing the {w}' for w in ws]),normalize=True) for k,ws in [('M1',words),('M2',short)]}
scale=float(net.full_model.logit_scale.exp().detach());features={v:np.load(source/(v+'_features.npy'),mmap_mode='r') for v in ['B12','V12']}
def extracted(inp):
 with torch.inference_mode():
  trunk.forward_features(inp)
  return {v:F.normalize(trunk.norm(capture[v])[:,1:],dim=-1) for v in features}
def probabilities(f,which):
 with torch.inference_mode():return (scale*(F.normalize(proj(f.float()),dim=-1)@texts[which].T)).softmax(-1).cpu().numpy()
x=image_tensor(crop_image(plane(0),rr[0]['box']),448)[None];e=extracted(x);e2=extracted(x);checks={}
for v in features:
 stored=torch.from_numpy(np.asarray(features[v][0],np.float32).copy())[None]
 with torch.inference_mode():
  direct=F.normalize(proj(trunk.norm(capture[v])[:,1:]),dim=-1);normalized=F.normalize(proj(e2[v]),dim=-1)
 checks[v]=dict(tokens=list(e[v].shape),deterministic=bool(torch.equal(e[v],e2[v])),cached_max_abs=float((stored-e2[v]).abs().max()),cached_cosine=float(F.cosine_similarity(stored,e2[v],dim=-1).mean()),projection_direction_max_abs=float((direct-normalized).abs().max()))
 assert checks[v]['deterministic'] and checks[v]['cached_cosine']>.9999
# Spatial inverse for the M3 interleaved sampling centers; existing inverse for28.
def inverse56(g,r,mode):
 side=r['box'][2];q=(torch.arange(side,dtype=torch.float32)+.5)*(448/side)-.5;idx=(q-7.5)/8;norm=2*(idx+.5)/56-1;yy,xx=torch.meshgrid(norm,norm,indexing='ij');grid=torch.stack([xx,yy],-1)[None]
 a=F.grid_sample(torch.as_tensor(g,dtype=torch.float32)[None,None],grid,mode=mode,padding_mode='border',align_corners=False)[0,0].numpy();y,x,s=r['box'];h,w=r['shape'];out=np.zeros((h,w),np.float32);ya,xa=max(y,0),max(x,0);yb,xb=min(y+s,h),min(x+s,w)
 if yb>ya and xb>xa:out[ya:yb,xa:xb]=a[ya-y:yb-y,xa-x:xb-x]
 return out
def predict(probs,im,r):
 raw=probs.argmax(-1);out={k:np.zeros((4,*im.shape),np.uint8) for k in ['hard','soft_f1']};inv=inverse56 if len(raw)==56 else lambda g,r,m:inverse_grid(g,r,m,0)
 if r['flags']['constant'] or r['flags']['empty_body']:return out
 for oi,wi in [(0,0),(3,1),(1,2)]:
  masks={'hard':inv((raw==wi).astype(np.float32),r,'nearest')>=.5,'soft_f1':guided(im,inv(probs[:,:,wi],r,'bilinear'))>=.5}
  for kind,m in masks.items():
   if oi==1:
    for idx,p in zip([1,2],side_components(m,r['body_bbox'],kind!='hard')):out[kind][idx]=finish(p) if kind!='hard' else p
   else:out[kind][oi]=finish(largest(m,np.ones((3,3),int))) if kind!='hard' else m
 return out
arrays={};maps={}
for arm in ['M1','M2','M3']:
 for v in features:
  d=dest/(arm+'-'+v);d.mkdir();grid=56 if arm=='M3' else 28
  maps[arm,v]=np.lib.format.open_memmap(d/'organ_probabilities.npy',mode='w+',dtype=np.float16,shape=(len(rr),grid,grid,3))
  for kind in ['hard','soft_f1']:arrays[arm,v,kind]=np.lib.format.open_memmap(d/(kind+'.npy'),mode='w+',dtype=np.uint8,shape=(len(rr),4,12800))
t0=time.monotonic()
for start in range(0,len(rr),8):
 ids=list(range(start,min(len(rr),start+8)));ims=[plane(i) for i in ids];inp=torch.stack([image_tensor(crop_image(im,rr[i]['box']),448) for i,im in zip(ids,ims)])
 p={}
 for v in features:
  f=torch.from_numpy(np.asarray(features[v][ids],np.float32))
  for arm in ['M1','M2']:p[arm,v]=probabilities(f,arm).reshape(len(ids),28,28,-1)
  p['M3',v]=np.zeros((len(ids),56,56,15),np.float32);p['M3',v][:,::2,::2]=p['M1',v]
 padded=F.pad(inp,(0,8,0,8),mode='reflect')
 for dy,dx in [(0,8),(8,0),(8,8)]:
  ee=extracted(padded[:,:,dy:dy+448,dx:dx+448])
  for v in features:p['M3',v][:,dy//8::2,dx//8::2]=probabilities(ee[v].half().float(),'M1').reshape(len(ids),28,28,15)
 for (arm,v),pp in p.items():
  maps[arm,v][ids]=pp[:,:,:,:3]
  for j,i in enumerate(ids):
   pr=predict(pp[j],ims[j],rr[i]);h,w=ims[j].shape
   for kind in pr:
    pad=np.zeros((4,320,320),np.uint8);pad[:,:h,:w]=pr[kind];arrays[arm,v,kind][i]=np.packbits(pad.reshape(4,-1),axis=1)
 if start%80==0:print('DENSE',seq,start,len(rr),'seconds',round(time.monotonic()-t0,1),flush=True)
for a in list(arrays.values())+list(maps.values()):a.flush()
dump(dest/'checks.json',dict(checks=checks,eval=not net.training,all_frozen=all(not p.requires_grad for p in net.parameters()),visual=str(net.full_model.visual.head),pool=str(trunk.global_pool),logit_scale=scale,temperature=1/scale,preprocessing=spec['preprocess_cfg'],backbone_sha256=sha(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin'),source_functions=PROVENANCE,verified=verified,dense_seconds=time.monotonic()-t0))
# Part 2: exact reference partition dimensions, no labels.
embed_cache={};fitrecords={}
for v in features:
 for seed in range(3):
  folder=dest/f'part2_{v}_s{seed}';folder.mkdir()
  if seed==0:
   fit=read(source/v/'fit.json');grids=np.load(source/v/'raw_clusters.npy');centers=np.load(source/v/'centers.npy')
  else:
   feat=features[v];sample=np.concatenate([np.asarray(feat[i],np.float32)[geom[i,:,0]>0] if mode=='repaired' else np.asarray(feat[i],np.float32) for i in range(len(rr))]);km=KMeans(n_clusters=8,random_state=seed,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd').fit(sample);centers=km.cluster_centers_;count=len(sample);del sample
   sums=np.zeros((8,3),np.float64);near=[[] for _ in range(8)];grids=np.empty((len(rr),28,28),np.uint8)
   for i,r in enumerate(rr):
    d=distances(np.asarray(feat[i],np.float32),centers);a=d.argmin(1);grids[i]=a.reshape(28,28);body=np.flatnonzero(geom[i,:,0]>0)
    for c in range(8):
     use=body[a[body]==c];area=geom[i,use,0].astype(np.float64);sums[c,0]+=area.sum();sums[c,1:]+=(geom[i,use,1:]*area[:,None]).sum(0);order=body[np.lexsort((body,d[body,c]))[:200]];near[c]=sorted(near[c]+[(float(d[t,c]),i,int(t)) for t in order])[:200]
   n2,stats=select_n2(sums);keys=sorted({(i,t) for nn in near for _,i,t in nn});missing=[k for k in keys if k not in embed_cache]
   for start in range(0,len(missing),16):
    ks=missing[start:start+16];inputs=[]
    for i,t in ks:
     cx,cy=xy[i,t];inputs.append(image_tensor(crop_image(plane(i),[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112]),224))
    with torch.inference_mode():emb=net.full_model.encode_image(torch.stack(inputs),normalize=True).cpu().numpy()
    for k,value in zip(ks,emb):embed_cache[k]=value
   avg=np.stack([np.stack([embed_cache[(i,t)] for _,i,t in nn]).mean(0) for nn in near]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12);cos=avg@texts['M1'].numpy().T;sd=cos.std(0,keepdims=True);z=np.divide(cos-cos.mean(0,keepdims=True),sd,out=np.zeros_like(cos),where=sd>0);n1={o:int(z[:,words.index(o)].argmax()) for o in ['liver','spleen','kidney']};fit=dict(N1=n1,N2=n2,N3={o:n1[o] if n1[o]==n2[o] else None for o in n1},stats=stats,zscores=z.tolist(),cosines=cos.tolist(),fit_tokens=count,nearest=near)
  fit.update(seed=seed,source=v,sequence=seq,top3={o:[dict(cluster=int(c),z=float(fit['zscores'][c][words.index(o)])) for c in np.argsort(-np.array(fit['zscores'])[:,words.index(o)],kind='stable')[:3]] for o in ['liver','spleen','kidney']})
  for st in fit['stats']:
   x,y=st['x'],st['y'];eligible=st['area']>0
   st['N2_candidates']={'liver':dict(eligible=eligible and x<.5 and y<.5,score=st['area']),'spleen':dict(eligible=eligible and x>.5 and y>.5 and st['cluster']!=fit['N2']['liver'],score=st['area']),'kidney':dict(eligible=eligible and y>.5 and st['cluster'] not in [fit['N2']['liver'],fit['N2']['spleen']],score=-((x-.5)**2+(y-.75)**2) if eligible else None)}
  np.save(folder/'raw_clusters.npy',grids);np.save(folder/'centers.npy',centers);dump(folder/'fit.json',fit);fitrecords[v,seed]=fit
  print('PART2',seq,v,seed,fit['N1'],fit['N2'],flush=True)
comparisons=[]
from scipy.optimize import linear_sum_assignment
for seed in range(3):
 a=np.load(dest/f'part2_B12_s{seed}/raw_clusters.npy').ravel();b=np.load(dest/f'part2_V12_s{seed}/raw_clusters.npy').ravel();conf=np.bincount(a.astype(int)*8+b,minlength=64).reshape(8,8);ri,ci=linear_sum_assignment(-conf);mapping=dict(zip(ri.tolist(),ci.tolist()));bs=fitrecords['B12',seed]['N1']['spleen'];vs=fitrecords['V12',seed]['N1']['spleen'];comparisons.append(dict(seed=seed,ARI=float(adjusted_rand_score(a,b)),contingency=conf.tolist(),B12_to_V12=mapping,B12_spleen=bs,V12_spleen=vs,selected_spleen_overlap=int(conf[bs,vs]),B12_selected_pixels=int(conf[bs].sum()),V12_selected_pixels=int(conf[:,vs].sum()),selected_clusters_correspond=mapping[bs]==vs))
dump(dest/'partition_comparison.json',comparisons)
dump(dest/'stageA_ledger.json',dict(started=started,finished=now(),labels_read=False,reads=R));dump(dest/'stageA_complete.json',dict(timestamp=now(),script_sha256=sha(__file__),common_sha256=sha(OUT/'common.py'),declaration_sha256=sha(OUT/'DECLARED.md')))
print('COMPLETE',seq,flush=True)
