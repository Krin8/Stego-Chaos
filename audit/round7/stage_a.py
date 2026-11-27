from common import *
from types import SimpleNamespace
from functools import lru_cache
from sklearn.cluster import KMeans
import time,signal
R=guard(labels=False);begun=now();start=time.monotonic();mode=sys.argv[1];assert mode in ['benchmark','run']
def timeout(*a):raise TimeoutError('Declared six-hour Round7 StageA bound reached')
signal.signal(signal.SIGALRM,timeout);signal.alarm(21600)
assert sha(OUT/'DECLARED.md')==read(OUT/'MANIFEST.json')['declaration_sha256']
old=ROOT/'audit/round5';assert sha(old/'round5_manifest.json')=='db42ffb2c59d4a9b12d38e99be8cfacdb8971b13561394252b6364d940cdee3d';oldman=read(old/'round5_manifest.json');em=read(old/'phaseB/extraction_manifest.json');assert sha(old/'phaseB/extraction_manifest.json')==oldman['files']['phaseB/extraction_manifest.json']
rr=read(ROOT/'audit/naming/image_records.json');assert sha(ROOT/'audit/naming/image_records.json')==em['records_sha256'];fit=[i for i,r in enumerate(rr) if r['split']=='train'];test=[i for i,r in enumerate(rr) if r['split']=='val'];assert len(fit)==1869 and len(test)==472
assert not {rr[i]['patient'] for i in fit}&{rr[i]['patient'] for i in test}
fp=old/'phaseB/V12_features.npy';assert sha(fp)==em['files']['V12_features.npy'];cached=np.load(fp,mmap_mode='r');namebase=ROOT/'audit/naming';nameseal=read(namebase/'stageA_manifest.json');verified={str(fp):em['files']['V12_features.npy'],str(namebase/'image_records.json'):em['records_sha256']}
for rel in ['body_patch_geometry.npy','patch_centres_xy.npy']:
 assert sha(namebase/rel)==nameseal['output_sha256'][rel];verified[str(namebase/rel)]=sha(namebase/rel)
@lru_cache(maxsize=16)
def plane(i):
 with Image.open(rr[i]['image']) as im:return np.array(im,np.float32)/65535.
import wandb
from modules import BiomedCLIPFeaturizer
from open_clip.tokenizer import HFTokenizer
net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False);trunk=net.model;capture={}
trunk.blocks[-1].register_forward_pre_hook(lambda m,a:capture.__setitem__('V12',m.attn.proj(m.attn.qkv(m.norm1(a[0])).chunk(3,-1)[2])))
proj=net.full_model.visual.head.proj;assert proj.bias is None
spec=read(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json');tok=HFTokenizer(spec['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256)
words=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air'];prompts=['an axial abdominal CT image showing the '+w for w in words]
with torch.inference_mode():texts=net.full_model.encode_text(tok(prompts),normalize=True)
scale=float(net.full_model.logit_scale.exp().detach())
def extract(ids,res):
 inp=torch.stack([image_tensor(crop_image(plane(i),rr[i]['box']),res) for i in ids])
 with torch.inference_mode():trunk.forward_features(inp);return F.normalize(trunk.norm(capture['V12'])[:,1:],dim=-1).half().cpu().numpy()
def probs(f):
 with torch.inference_mode():return (scale*(F.normalize(proj(torch.tensor(np.asarray(f,np.float32))),dim=-1)@texts.T)).softmax(-1).numpy()
def refine(field,im,r):return finish(largest(guided(im,inverse_grid(field,r,'bilinear',0))>=.5,np.ones((3,3),int)))
def packed(hard,soft):return np.stack([np.packbits(hard.ravel()),np.packbits(soft.ravel())])
if mode=='benchmark':
 timings=[];ids=[fit[j] for j in np.linspace(0,len(fit)-1,20,dtype=int)]
 for res in [224,448]:
  t=time.monotonic()
  for j in range(0,20,8):
   ii=ids[j:j+8];feat=extract(ii,res);ps=probs(feat);grid=res//16
   for k,i in enumerate(ii):refine(ps[k,:,0].reshape(grid,grid),plane(i),rr[i])
  timings.append(dict(input=res,seconds_20=time.monotonic()-t))
 # Conservative allowance: both full forward passes even though448 is reused;
 # 6x1600 representative crops, plus10minutes per fit/naming/refinement run.
 projection=sum(t['seconds_20']/20*len(rr) for t in timings)+timings[0]['seconds_20']/20*(6*1600)+6*600
 f1=extract(ids[:2],448);f2=extract(ids[:2],448);assert np.array_equal(f1,f2);err=float(np.max(np.abs(f1.astype(np.float32)-np.asarray(cached[ids[:2]],np.float32))));assert err<.001
 dump(OUT/'TIMING.json',dict(timestamp=now(),sample_indices=ids,sample_ids=[rr[i]['sample_id'] for i in ids],measurements=timings,projected_seconds_conservative=projection,allowance='both resolutions full forwards +9600crop embeds at224 +600seconds per each of6fits/naming/refinement; not a measured KMeans benchmark',exceeds6h=projection>21600,cache_max_abs=err,deterministic=True,eval=not net.training,all_frozen=all(not p.requires_grad for p in net.parameters()),script_sha256=sha(__file__),verified=verified))
 dump(OUT/'benchmark_ledger.json',dict(started=begun,finished=now(),labels_read=False,reads=R));print('TIMING',timings,'projected hours',projection/3600,flush=True);sys.exit(2 if projection>21600 else 0)
assert not read(OUT/'TIMING.json')['exceeds6h'];assert read(OUT/'TIMING.json')['script_sha256']==sha(__file__)
dump(OUT/'records.json',rr);np.save(OUT/'text_embeddings.npy',texts.numpy());embed={}
for res in [224,448]:
 d=OUT/f'CT_{res}';d.mkdir();grid=res//16
 if res==448:
  feat=cached;geom=np.load(namebase/'body_patch_geometry.npy',mmap_mode='r');xy=np.load(namebase/'patch_centres_xy.npy',mmap_mode='r')
 else:
  feat=np.lib.format.open_memmap(d/'V12_features.npy',mode='w+',dtype=np.float16,shape=(len(rr),grid*grid,768));geom=np.zeros((len(rr),grid*grid,5),np.float32);xy=np.zeros((len(rr),grid*grid,2),np.float32);yy,xx=np.mgrid[-5:6,-5:6];disk=xx*xx+yy*yy<=25
  for j in range(0,len(rr),8):
   ids=list(range(j,min(j+8,len(rr))));feat[ids]=extract(ids,res)
   for i in ids:
    r=rr[i];ds=pydicom.dcmread(r['dicom']);hu=ds.pixel_array.astype(np.float32)*float(getattr(ds,'RescaleSlope',1))+float(getattr(ds,'RescaleIntercept',0));body=ndi.binary_fill_holes(largest(ndi.binary_opening(hu>-500,structure=disk),np.ones((3,3),int)));ys,xs=np.where(body);assert len(ys);y0,x0,side=r['box'];gy,gx=np.mgrid[:grid,:grid];cy=y0+(gy.ravel()+.5)*side/grid-.5;cx=x0+(gx.ravel()+.5)*side/grid-.5;xy[i]=np.stack([cx,cy],1);ix=np.floor(cx+.5).astype(int);iy=np.floor(cy+.5).astype(int);inside=(ix>=0)&(iy>=0)&(ix<512)&(iy<512);eligible=inside.copy();eligible[inside]=body[iy[inside],ix[inside]]
    for t in np.flatnonzero(eligible):
     row,col=divmod(int(t),grid);ya=max(0,int(np.ceil(y0+row*side/grid-.5)));yb=min(512,int(np.ceil(y0+(row+1)*side/grid-.5)));xa=max(0,int(np.ceil(x0+col*side/grid-.5)));xb=min(512,int(np.ceil(x0+(col+1)*side/grid-.5)));pixels=hu[ya:yb,xa:xb][body[ya:yb,xa:xb]];assert len(pixels);geom[i,t]=[1,(cx[t]-xs.min())/max(1,xs.max()-xs.min()),(cy[t]-ys.min())/max(1,ys.max()-ys.min()),pixels.mean(),len(pixels)]
   if j%160==0:print('FEATURES',res,j,len(rr),'seconds',round(time.monotonic()-start),flush=True)
  feat.flush();np.save(d/'geometry.npy',geom);np.save(d/'centres_xy.npy',xy)
 predictions=np.lib.format.open_memmap(d/'M1_V12.npy',mode='w+',dtype=np.uint8,shape=(len(test),2,32768))
 for j,i in enumerate(test):
  pp=probs(feat[i]).reshape(grid,grid,15);hard=inverse_grid((pp.argmax(-1)==0).astype(np.float32),rr[i],'nearest',0)>=.5;soft=refine(pp[:,:,0],plane(i),rr[i]);predictions[j]=packed(hard,soft)
 predictions.flush();print('DENSE_DONE',res,flush=True)
 for seed in [0,1,2]:
  t0=time.monotonic();folder=d/f'k8_s{seed}';folder.mkdir();sample=np.concatenate([np.asarray(feat[i],np.float32)[geom[i,:,0]>0] for i in fit]);km=KMeans(n_clusters=8,random_state=seed,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd').fit(sample);centers=km.cluster_centers_;n=len(sample);gaps=[]
  for j in range(0,n,65536):
   ds=distances(sample[j:j+65536],centers);two=np.partition(ds,1,axis=1)[:,:2];gaps.append(two[:,1]-two[:,0])
  temp=max(1e-6,float(np.median(np.concatenate(gaps)))/np.log(4));del sample,gaps
  sums=np.zeros((8,4),np.float64);near=[[] for _ in range(8)]
  for i in fit:
   ds=distances(np.asarray(feat[i],np.float32),centers);assignment=ds.argmin(1);body=np.flatnonzero(geom[i,:,0]>0)
   for c in range(8):
    use=body[assignment[body]==c];sums[c,0]+=len(use);sums[c,1:]+=geom[i,use,1:4].astype(np.float64).sum(0);order=body[np.lexsort((body,ds[body,c]))[:200]];near[c]=sorted(near[c]+[(float(ds[t,c]),i,int(t)) for t in order])[:200]
  stats=[]
  for c in range(8):
   count=sums[c,0];x,y,h=sums[c,1:]/count if count else (1,1,0);stats.append(dict(cluster=c,body_patches=int(count),area=float(count/max(1,sums[:,0].sum())),centroid_x=float(x),centroid_y=float(y),mean_HU=float(h),candidate=bool(count and x<.5 and y<.6 and 40<=h<=180)))
  possible=[s for s in stats if s['candidate']];n2=max(possible,key=lambda s:s['area'])['cluster'] if possible else None;keys=sorted({(res,i,t) for nn in near for _,i,t in nn});missing=[k for k in keys if k not in embed]
  for j in range(0,len(missing),16):
   ks=missing[j:j+16];inp=[]
   for _,i,t in ks:
    cx,cy=xy[i,t];inp.append(image_tensor(crop_image(plane(i),[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112]),224))
   with torch.inference_mode():ee=net.full_model.encode_image(torch.stack(inp),normalize=True).numpy()
   for k,value in zip(ks,ee):embed[k]=value
  avg=np.stack([np.stack([embed[res,i,t] for _,i,t in nn]).mean(0) for nn in near]);avg/=np.maximum(np.linalg.norm(avg,axis=1,keepdims=True),1e-12);sim=avg@texts.numpy().T;sd=sim.std(0,keepdims=True);z=np.divide(sim-sim.mean(0,keepdims=True),sd,out=np.zeros_like(sim),where=sd>0);n1=int(z[:,0].argmax());n3=n1 if n1==n2 else None
  np.save(folder/'centers.npy',centers);dump(folder/'fit.json',dict(seed=seed,input=res,N1=n1,N2=n2,N3=n3,temperature=temp,stats=stats,zscores=z.tolist(),nearest=near,fit_tokens=n,fit_patient_ids=sorted({str(rr[i]['patient']) for i in fit},key=int),test_indices=test,iterations=int(km.n_iter_),labels_read=False))
  arr=np.lib.format.open_memmap(folder/'predictions.npy',mode='w+',dtype=np.uint8,shape=(len(test),2,32768))
  for j,i in enumerate(test):
   if n3 is None:arr[j]=0;continue
   ds=distances(np.asarray(feat[i],np.float32),centers);hard=inverse_grid((ds.argmin(1)==n3).reshape(grid,grid).astype(np.float32),rr[i],'nearest',0)>=.5;w=np.exp(-(ds-ds.min(1,keepdims=True))/temp);w/=w.sum(1,keepdims=True);soft=refine(w[:,n3].reshape(grid,grid),plane(i),rr[i]);arr[j]=packed(hard,soft)
  arr.flush();print('FIT_DONE',res,seed,n1,n2,n3,'seconds',round(time.monotonic()-t0),flush=True)
 dump(d/'metadata.json',dict(input=res,grid=grid,test_indices=test,test_ids=[rr[i]['sample_id'] for i in test],source_feature_sha256=sha(fp if res==448 else d/'V12_features.npy'),prompts=prompts,logit_scale=scale,backbone_sha256=sha(ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin')))
dump(OUT/'stageA_ledger.json',dict(started=begun,finished=now(),labels_read=False,reads=R,source_functions=PROVENANCE,verified=verified,seconds=time.monotonic()-start))
# Hash MRI predictions/probabilities and historical records without opening score content.
r6=ROOT/'audit/round6_mri';fm=read(r6/'FINAL_MANIFEST.json');assert sha(r6/'FINAL_MANIFEST.json')==(r6/'final_manifest.sha256').read_text().split()[0];used={}
for seq in ['T1DUAL','T2SPIR']:
 for rel in [f'{seq}/records.json']+[f'{seq}/M1-V12/{f}' for f in ['hard.npy','soft_f1.npy','organ_probabilities.npy']]:assert sha(r6/rel)==fm['files'][rel];used[str(r6/rel)]=sha(r6/rel)
dump(OUT/'MRI_INPUT_HASHES.json',used)
files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['.cache','mpl','__pycache__']) and not p.name.endswith('.log') and not any(x.startswith('tmp') for x in p.relative_to(OUT).parts)}
dump(OUT/'STAGE_A_SEAL.json',dict(timestamp=now(),declaration_sha256=sha(OUT/'DECLARED.md'),labels_read=False,files=files));print('SEALED',sha(OUT/'STAGE_A_SEAL.json'),flush=True)
