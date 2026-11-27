"""Authorized raw-input Round16 Stage A v2. No labels; no prior artifact writes."""
import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
AUD=Path(__file__).resolve().parent;ROOT=AUD.parents[2];SCR=Path.home()/'stego_scratch/round16_v2';OLD=Path.home()/'stego_scratch/round16';CACHE=SCR/'features_third';OUT=SCR/'stageA';REC=AUD/'rerun_records'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(SCR),MPLCONFIGDIR=str(SCR/'mpl'),XDG_CACHE_HOME=str(SCR/'cache'),HF_HOME=str(Path.home()/'.cache/huggingface'))
sys.path[:0]=[str(AUD),str(ROOT/'src'),str(ROOT/'audit/round13')]
import json,hashlib,shutil,time,datetime,ast,zipfile,gzip,math,argparse,copy,io
READS=set();IMAGE_MEMBERS={};SOURCE={}
def access_guard(event,args):
 if event=='socket.connect':raise PermissionError('network forbidden')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];wr=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if wr:
   if not(p.is_relative_to(SCR) or p.is_relative_to(REC) or str(p)=='/dev/null'):raise PermissionError('write outside v2 '+str(p))
  else:
   s=str(p).lower()
   if '/ground/' in s or '/labels/' in s or 'scoring_masks' in s or p.name.endswith('_labels.npy'):raise PermissionError('label file forbidden '+str(p))
   if p.exists() and getattr(p.stat(),'st_flags',0)&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
   READS.add(str(p))
sys.addaudithook(access_guard)
for p in [SCR/'timing',CACHE,OUT,REC]:p.mkdir(parents=True,exist_ok=True)
import numpy as np,torch,nibabel as nib
import torch.nn.functional as F
from scipy import ndimage as ndi
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from torchvision.transforms import functional as TF,InterpolationMode
from PIL import Image
from types import SimpleNamespace
from chaos_preprocessing import normalize_pixels,MEAN,STD
from geometry import to_canonical
from parity_geometry_sample import geometry
from frozen_reuse import REUSED,source_block,update_nearest,update_sums,distances,NAMING
MIN_FREE=15.;SAMPLE_N=1_000_000;KS=(8,12,16);ORGS=('liver','spleen');THRS=(.50,.30,.10);ARCH=ROOT/'external_data/amos22/amos22.zip'
torch.set_num_threads(2);torch.set_grad_enabled(False)
# Source functions imported by AST verbatim to avoid earlier scripts' top-level writes.
def reuse(path,names):
 source=path.read_text();tree=ast.parse(source);SOURCE[str(path)]=hashlib.sha256(source.encode()).hexdigest()
 for name in names:
  n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);source_block(path,n.lineno,n.end_lineno,name);exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),globals())
reuse(ROOT/'audit/final_pipeline_n3/segment_ct.py',['body_box','crop_image','image_tensor','inverse_grid','guided','largest'])
V1=ROOT/'audit/round16/stageA_support/stageA_run.py'
reuse(V1,['sha_file','sha_bytes','free_gib','gate','atomic_json','atomic_npy','atomic_npz','load_inputs','load_archive_vol','sample_fold','extract_sample','dist_matrix','read_fit','scores_phase','render_f1','regression_phase'])
# Restrict archive member decoding to the DEV image allowlist. No label member can be opened.
_zipopen=zipfile.ZipFile.open
def zipopen(self,name,mode='r',*a,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
 archive_path=Path(self.filename).resolve() if self.filename is not None else None
 if archive_path is not None and archive_path.is_relative_to(OUT/'scores') and mode in ('r','w') and member in ('cluster_ids.npy','liver_soft.npy','spleen_soft.npy'):
  return _zipopen(self,name,mode,*a,**kw)
 if mode!='r' or member not in IMAGE_MEMBERS:raise PermissionError('archive member forbidden '+member)
 return _zipopen(self,name,mode,*a,**kw)
zipfile.ZipFile.open=zipopen

def preflight():
 expected={'DECLARED.md':'92bf761c9657d5bf9aada9cac9fa1b02198aa2217df34e6c7adc9fa0fc133c4c','DECLARED_AMENDMENT.md':'5a8539e4232b7b2be56c150c881f395202ffed89d4c9c78525a217625ff7dcd4','DECLARED_ADDENDUM_2.md':'bec38bbbba9255831985dde0fe419cff712ffc5b027d13d12728d37a29aa4a92'}
 for name,h in expected.items():assert sha_file(ROOT/'audit/round16'/name)==h,name
 assert sha_file(AUD/'DECLARED_ADDENDUM_4.md')=='b8b8b0ab8953d1bb05322369bb4b086af550fff1c868074c78ff77e75bd98307'
 gates=json.loads((AUD/'resumed_parity/ALL_GATES_PASS.json').read_text());assert all(gates['gates'].values())
 for p,h in gates['evidence_sha256'].items():assert sha_file(p)==h,p
 assert json.loads((AUD/'EMPTY_BODY_CHECK.json').read_text())['empty_slices']==0
 gate('preflight')
 fold=OLD/'fold_membership.json';dst=SCR/'fold_membership.json'
 if dst.exists():assert sha_file(dst)==sha_file(fold)
 else:atomic_json(dst,json.loads(fold.read_text()))
 # Match original bytes, not a differently serialized JSON.
 if sha_file(dst)!=sha_file(fold):dst.write_bytes(fold.read_bytes())
 assert sha_file(dst)==sha_file(fold)
 rows,folds,test=load_inputs();IMAGE_MEMBERS.update({r['source_zip_member']:r['case_id'] for r in rows})
 atomic_json(REC/'PRE_RUN.json',{'fold_manifest_sha256':sha_file(fold),'folds':folds,'declarations':expected,'source_sha256':SOURCE,'script_sha256':sha_file(__file__),'no_test_images':True,'labels_opened':0,'empty_body_policy':'frozen raise; v1 count zero'})
 return rows,folds

MODEL=None;NET=None
def model():
 global MODEL,NET
 if MODEL is not None:return NET,MODEL
 gate('load frozen BiomedCLIP')
 import open_clip
 weight=OLD/'BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin';assert sha_file(weight)=='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be'
 orig=open_clip.create_model_and_transforms;open_clip.create_model_and_transforms=lambda *a,**kw:orig(*a,**{**kw,'pretrained':str(weight)})
 from modules import BiomedCLIPFeaturizer
 NET=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False);MODEL=NET.full_model
 return NET,MODEL

def extract(rows):
 net,_=model();mp=CACHE/'ALL_DEV_CASES.json';manifest=json.loads(mp.read_text()) if mp.exists() else {'cases':{},'labels_opened':0,'raw_rerun':True,'geometry_dtype':'float32','features_dtype':'float16'}
 with zipfile.ZipFile(ARCH) as z:
  for ci,r in enumerate(rows):
   c=r['case_id'];gate('extract case '+c)
   if c in manifest['cases']:
    for name,h in manifest['cases'][c]['output_sha256'].items():assert sha_file(CACHE/name)==h,name
    continue
   ts=time.monotonic();vol,imh=load_archive_vol(z,r);zs=list(range(0,len(vol),3));feats=np.empty((len(zs),784,768),np.float16);gg=np.empty((len(zs),784,5),np.float32);xy=np.empty((len(zs),784,2),np.float32);boxes=[];empty=[]
   for j,zi in enumerate(zs):
    gate(f'extraction {c} z{zi}');hu=vol[zi];window=np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.;box,e=body_box(window);x=image_tensor(crop_image(window,box),448)
    with torch.inference_mode():f=F.normalize(net(x[None])[0],dim=1)[0].permute(1,2,0).contiguous().numpy()
    feats[j]=f.reshape(784,768).astype(np.float16);gg[j],xy[j]=geometry(hu,{'box':box,'stem':c+':'+str(zi)});boxes.append(box);empty.append(bool(e))
   body=gg[:,:,0]>0;oldmeta=json.loads((OLD/'features_third'/f'{c}.json').read_text());oldf=np.load(OLD/'features_third'/f'{c}.npy',mmap_mode='r');oldb=np.load(OLD/'features_third'/f'{c}_body.npy',mmap_mode='r')
   parity={'features_bitwise_equal':bool(np.array_equal(feats,oldf)),'body_bitwise_equal':bool(np.array_equal(body,oldb)),'boxes_equal':boxes==oldmeta['boxes'],'z_equal':zs==oldmeta['z_indices'],'raw_image_sha_equal':imh==oldmeta['image_member_sha256']}
   if not all(parity.values()):atomic_json(REC/(c+'_FEATURE_DIFFERENCE.json'),parity);raise RuntimeError('STOP unexplained unchanged feature/body difference '+c)
   arrays={c+'.npy':feats,c+'_body.npy':body,c+'_geometry.npy':gg,c+'_patchmeta.npy':gg[:,:,1:4],c+'_centres_xy.npy':xy}
   for name,a in arrays.items():atomic_npy(CACHE/name,a)
   metadata={'case_id':c,'z_indices':zs,'boxes':boxes,'empty_body':empty,'image_member':r['source_zip_member'],'image_member_sha256':imh,'feature_shape':list(feats.shape),'seconds':time.monotonic()-ts,'v1_parity':parity,'labels_opened':0};atomic_json(CACHE/(c+'.json'),metadata)
   manifest['cases'][c]={'output_sha256':{name:sha_file(CACHE/name) for name in list(arrays)+[c+'.json']},'samples':len(zs),'body_patches':int(body.sum()),'seconds':metadata['seconds'],'v1_parity':parity};atomic_json(mp,manifest)
   print('EXTRACTED',ci+1,len(rows),c,len(zs),round(metadata['seconds'],2),'free',round(free_gib(),3),flush=True);del vol,feats,gg,xy,arrays,oldf,oldb
 assert len(manifest['cases'])==128;assert sum(v['samples'] for v in manifest['cases'].values())==6768
 print('EXTRACTION_COMPLETE',flush=True)

def fit(rows,folds):
 summary=[]
 for fid in range(5):
  gate(f'fit sample fold{fid}');train=set(r['case_id'] for r in rows)-set(folds[str(fid)]);seed,chosen,sizes,total=sample_fold(rows,train,fid);fd=OUT/'fits'/f'fold_{fid}';sp=fd/'sample_flat_patch_ids.npy';atomic_npy(sp,chosen)
  assert np.array_equal(chosen,np.load(OLD/'stageA/fits'/f'fold_{fid}'/'sample_flat_patch_ids.npy')),fid
  sample=extract_sample(rows,train,chosen,total);tempfile=SCR/'timing/current_sample.npy';atomic_npy(tempfile,sample);sample_sha=sha_file(tempfile);oldrec=json.loads((OLD/'stageA/fits'/f'fold_{fid}'/'K8_fit.json').read_text());assert sample_sha==oldrec['sample_sha256'];tempfile.unlink();recs=[]
  for k in KS:
   gate(f'refit fold{fid} K{k}');ts=time.monotonic()
   # v1's timed fold0/K8 used an independent sample; preserve that sample lifecycle.
   x=sample.copy() if fid==0 and k==8 else sample
   with threadpool_limits(limits=2):km=KMeans(n_clusters=k,n_init=3,max_iter=100,tol=1e-4,algorithm='lloyd',init='k-means++',random_state=seed,copy_x=False).fit(x)
   seconds=time.monotonic()-ts;cent=km.cluster_centers_.astype(np.float32);prior=np.load(OLD/'stageA/fits'/f'fold_{fid}'/f'K{k}_centers.npy');eq=bool(np.array_equal(cent,prior));delta=float(abs(cent-prior).max());kp=fd/f'K{k}_centers.npy';atomic_npy(kp,cent)
   gaps=np.empty(SAMPLE_N,np.float32)
   for st in range(0,SAMPLE_N,50000):d=dist_matrix(sample[st:st+50000],cent);two=np.partition(d,1,axis=1)[:,:2];gaps[st:st+len(d)]=two[:,1]-two[:,0]
   temperature=max(float(np.median(gaps))/math.log(4),1e-6);previous=json.loads((OLD/'stageA/fits'/f'fold_{fid}'/f'K{k}_fit.json').read_text());rec={**previous,'fit_seconds':seconds,'iterations':int(km.n_iter_),'centers_sha256':sha_file(kp),'sample_sha256':sample_sha,'sample_ids_sha256':sha_file(sp),'temperature':temperature,'reused_timed_fit':False,'v1_centers_bitwise_equal':eq,'v1_centers_max_abs_difference':delta,'v1_temperature_equal':temperature==previous['temperature'],'raw_rerun':True};atomic_json(fd/f'K{k}_fit.json',rec)
   if not eq or temperature!=previous['temperature']:raise RuntimeError(f'STOP unexplained fit difference fold{fid} K{k}')
   recs.append(rec);print('REFIT',fid,k,round(seconds,3),'bitwise',eq,flush=True);del km,x,cent,gaps
  summary.append({'fold':fid,'train_ids':sorted(train),'heldout_ids':sorted(folds[str(fid)]),'sample_seed':seed,'sample_ids_sha256':sha_file(sp),'fits':recs});atomic_json(OUT/'fold_membership_and_fits.json',{'folds':summary,'labels_opened':0});del sample,chosen

# Exact frozen per-cluster accumulation and N1 scoring AST, parameterized only for declared K/organ.
class KWidth(ast.NodeTransformer):
 def visit_Call(self,node):
  self.generic_visit(node)
  if isinstance(node.func,ast.Name) and node.func.id=='range' and len(node.args)==1 and isinstance(node.args[0],ast.Constant) and node.args[0].value==8:node.args[0]=ast.Name(id='k',ctx=ast.Load())
  return node
class TargetColumn(ast.NodeTransformer):
 def visit_Subscript(self,node):
  self.generic_visit(node)
  if isinstance(node.value,ast.Name) and node.value.id=='z' and isinstance(node.slice,ast.Tuple) and len(node.slice.elts)==2 and isinstance(node.slice.elts[0],ast.Slice) and isinstance(node.slice.elts[1],ast.Constant) and node.slice.elts[1].value==0:node.slice.elts[1]=ast.Name(id='target_column',ctx=ast.Load())
  return node
ntree=ast.parse(NAMING.read_text());scoreloop=next(n for n in ntree.body if isinstance(n,ast.For) and ast.unparse(n.target)=='(key, r)' and ast.unparse(n.iter)=='fit_records.items()');source_block(NAMING,scoreloop.lineno,scoreloop.end_lineno,'frozen_N1_score_parameterized_K_target');scorebody=[copy.deepcopy(n) for n in scoreloop.body if not isinstance(n,ast.Expr)];scorecode=compile(ast.fix_missing_locations(TargetColumn().visit(KWidth().visit(ast.Module(body=scorebody,type_ignores=[])))),str(NAMING),'exec')

def name(rows,folds):
 _,m=model();from open_clip.tokenizer import HFTokenizer
 cfg=json.loads((ROOT/'src/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json').read_text());tok=HFTokenizer(cfg['model_cfg']['text_cfg']['hf_tokenizer_name'],context_length=256);words=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air'];prompts=['an axial abdominal CT image showing the '+w for w in words];sprompts=prompts.copy();sprompts[1]='an axial CT image of the abdomen showing the spleen'
 with torch.inference_mode():texts={o:m.encode_text(tok(pp),normalize=True).cpu().numpy() for o,pp in [('liver',prompts),('spleen',sprompts)]}
 by={r['case_id']:r for r in rows};allnames=[]
 for fid in range(5):
  train=sorted(set(by)-set(folds[str(fid)]))
  for k in KS:
   gate(f'name fold{fid} K{k}');start=time.monotonic();cent,fitrec=read_fit(fid,k);dp=OUT/'naming'/f'fold_{fid}'/f'K{k}';sums=np.zeros((k,4),np.float64);nearest=[[] for _ in range(k)];smap=[]
   for c in train:
    feat=np.load(CACHE/(c+'.npy'),mmap_mode='r');geom=np.load(CACHE/(c+'_geometry.npy'),mmap_mode='r')
    for si in range(len(feat)):
     gs=len(smap);smap.append((c,si));d=distances(feat[si].astype(np.float32),cent);assignment=d.argmin(1);bt=np.flatnonzero(geom[si,:,0]>0)
     for cl in range(k):
      use=np.flatnonzero((assignment==cl)&(geom[si,:,0]>0));update_sums(sums,cl,geom,si,use);update_nearest(nearest,cl,d,bt,gs)
   stats=[]
   for cl in range(k):
    count=sums[cl,0]
    if not count or len(nearest[cl])<200:raise RuntimeError('empty cluster/N1 list short')
    x,y,h=sums[cl,1:]/count;stats.append(dict(cluster=cl,body_patches=int(count),area=float(count/sums[:,0].sum()),centroid_x=float(x),centroid_y=float(y),mean_HU=float(h),candidate=bool(x<.5 and y<.6 and 40<=h<=180)))
   lc=[s for s in stats if s['candidate']];n2l=max(lc,key=lambda s:s['area'])['cluster'] if lc else None
   nrec=[[{'rank':rank,'distance':d,'global_slice_index':gs,'case_id':smap[gs][0],'slice_row':smap[gs][1],'patch_index':p} for rank,(d,gs,p) in enumerate(nn)] for nn in nearest];atomic_json(dp/'nearest200.json',{'fold':fid,'K':k,'clusters':nrec,'rule':'frozen all eligible patches; full sort(distance,global image index,patch), then200'})
   items={}
   for cl,nn in enumerate(nrec):
    for v in nn:items.setdefault(v['case_id'],[]).append((cl,v['rank'],v['slice_row'],v['patch_index']))
   em=np.empty((k,200,512),np.float32)
   with zipfile.ZipFile(ARCH) as z:
    for c in sorted(items):
     gate(f'N1 crops {c} fold{fid} K{k}');vol,_=load_archive_vol(z,by[c]);meta=json.loads((CACHE/(c+'.json')).read_text());centxy=np.load(CACHE/(c+'_centres_xy.npy'),mmap_mode='r')
     for st in range(0,len(items[c]),16):
      batch=items[c][st:st+16];inp=[]
      for cl,rank,si,p in batch:
       im=np.rint(normalize_pixels(vol[meta['z_indices'][si]],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.;cx,cy=centxy[si,p];box=[int(np.floor(cy+.5))-56,int(np.floor(cx+.5))-56,112];inp.append(image_tensor(crop_image(im,box),224))
      with torch.inference_mode():emb=m.encode_image(torch.stack(inp),normalize=True).cpu().numpy()
      for item,val in zip(batch,emb):em[item[0],item[1]]=val
     del vol
   # Exact frozen scoring body uses virtual keys to preserve each cluster's ordered crop embeddings.
   nn=[[dict(image_index=cl,patch_index=j) for j in range(200)] for cl in range(k)];look={(cl,j):cl*200+j for cl in range(k) for j in range(200)};ranks={};n1={};n2={'liver':n2l};n3={}
   for o,col in [('liver',0),('spleen',1)]:
    if o=='spleen':
     sc=[s for s in stats if s['cluster']!=n3['liver'] and s['centroid_x']>.5 and s['centroid_y']>.5 and 30<=s['mean_HU']<=200];n2[o]=max(sc,key=lambda s:s['area'])['cluster'] if sc else None
    env=dict(np=np,k=k,target_column=col,objects=words,embedding=em.reshape(-1,512),lookup=look,text_embeddings=texts[o],r={'nearest':nn,'N2':{'selected_cluster':n2[o]}});exec(scorecode,env);ranks[o]=env['r']['N1'];n1[o]=ranks[o]['selected_cluster'];n3[o]=env['r']['N3']['selected_cluster']
   atomic_npy(dp/'mean_image_embeddings.npy',env['averages']);obj={'fold':fid,'K':k,'train_ids':train,'heldout_ids':sorted(folds[str(fid)]),'N1':n1,'N2':n2,'N3':n3,'N2_cluster_stats':stats,'N1_full_ranking':ranks,'prompts':{'liver':prompts,'spleen':sprompts},'temperature':fitrec['temperature'],'centers_sha256':sha_file(OUT/'fits'/f'fold_{fid}'/f'K{k}_centers.npy'),'nearest200_sha256':sha_file(dp/'nearest200.json'),'mean_image_embeddings_sha256':sha_file(dp/'mean_image_embeddings.npy'),'seconds':time.monotonic()-start,'labels_opened':0};atomic_json(dp/'naming.json',obj);allnames.append(obj);print('NAMED',fid,k,n1,n2,n3,round(obj['seconds'],2),flush=True)
 atomic_json(OUT/'naming'/'index.json',{'fits':allnames,'labels_opened':0})

def seal(rows,folds):
 gate('v2 preseal verification');idx=json.loads((OUT/'scores/index.json').read_text());assert idx['count']==1920
 for p in (OUT/'scores').glob('fold_*/K*/*.npz'):assert sha_file(p)==json.loads(p.with_suffix('.json').read_text())['sha256'],str(p)
 regs=list((OUT/'regression').glob('*.npy'));assert len(regs)==90
 expected=[('amos_0038',63),('amos_0006',48),('amos_0018',51),('amos_0021',63),('amos_0014',45)];samples=json.loads((OUT/'regression/sample_list.json').read_text())['samples'];assert [(r['case_id'],r['z_index']) for r in samples]==expected
 names=json.loads((OUT/'naming/index.json').read_text())['fits'];diff=[]
 for n in names:
  old=json.loads((OLD/'stageA/naming'/f'fold_{n["fold"]}'/f'K{n["K"]}'/'naming.json').read_text())
  for o in ORGS:
   a={s:old[s][o] for s in ['N1','N2','N3']};b={s:n[s][o] for s in ['N1','N2','N3']};diff.append({'fold':n['fold'],'K':n['K'],'organ':o,'v1':a,'v2':b,'changed':a!=b})
 atomic_json(OUT/'V1_V2_NAMING_DIFF.json',{'rows':diff,'labels_opened':0,'v1_superseded':True})
 atomic_json(OUT/'LABEL_USE_LEDGER.json',{'DEV':0,'TEST':0,'MRI':0,'stage_b_started':False,'historical_TEST_label_inventory_started':False,'opened_image_members':IMAGE_MEMBERS,'opened_read_paths':sorted(READS),'source_reuse':REUSED})
 sources={str(p):sha_file(p) for p in [Path(__file__),AUD/'frozen_reuse.py',AUD/'parity_geometry_sample.py',NAMING,V1]}
 cachemanifest=json.loads((CACHE/'ALL_DEV_CASES.json').read_text());cachehashes={str(CACHE/n):h for r in cachemanifest['cases'].values() for n,h in r['output_sha256'].items()}
 for p,h in cachehashes.items():assert sha_file(p)==h,p
 outputs={str(p.relative_to(OUT)):sha_file(p) for p in sorted(OUT.rglob('*')) if p.is_file() and not p.name.startswith('stageA_manifest')}
 declarations={str(p):sha_file(p) for p in [ROOT/'audit/round16/DECLARED.md',ROOT/'audit/round16/DECLARED_AMENDMENT.md',ROOT/'audit/round16/DECLARED_ADDENDUM_2.md',AUD/'DECLARED_ADDENDUM_3.md',AUD/'DECLARED_ADDENDUM_4.md']}
 mf={'stage':'A v2 corrected image-only global seal','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'outputs_sha256':outputs,'feature_outputs_sha256':cachehashes,'feature_manifest_sha256':sha_file(CACHE/'ALL_DEV_CASES.json'),'source_sha256':sources,'declaration_sha256':declarations,'parity_gate_sha256':sha_file(AUD/'resumed_parity/ALL_GATES_PASS.json'),'folds':folds,'fold_manifest_sha256':sha_file(SCR/'fold_membership.json'),'fits':15,'score_units':1920,'regression_masks':90,'labels_opened':0,'stage_b_started':False,'free_GiB':free_gib()}
 atomic_json(OUT/'stageA_manifest.json',mf);h=sha_file(OUT/'stageA_manifest.json');(OUT/'stageA_manifest.sha256').write_text(h+'  stageA_manifest.json\n')
 for rel,d in outputs.items():assert sha_file(OUT/rel)==d,rel
 for p,d in cachehashes.items():assert sha_file(p)==d,p
 atomic_json(REC/'SEAL_VERIFIED.json',{'manifest':str(OUT/'stageA_manifest.json'),'sha256':h,'verified_output_count':len(outputs),'verified_cache_count':len(cachehashes),'labels_opened':0});print('V2_SEALED_VERIFIED',h,flush=True)

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['extract','fit','name','scores','regression','seal']);args=ap.parse_args();rows,folds=preflight()
 if args.phase=='extract':extract(rows)
 elif args.phase=='fit':fit(rows,folds)
 elif args.phase=='name':name(rows,folds)
 elif args.phase=='scores':scores_phase(rows,folds)
 elif args.phase=='regression':regression_phase(rows,folds)
 elif args.phase=='seal':seal(rows,folds)
