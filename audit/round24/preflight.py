"""Image-only Round24 amended correspondence preflight and 20-batch timing."""
import os,sys,json,hashlib,gzip,zipfile,shutil,time,datetime,ast,math,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];AUD=ROOT/'audit/round24';SCR=Path.home()/'stego_scratch/round24';SCR.mkdir(parents=True,exist_ok=True)
# Force every writable cache/output into this round's scratch or audit directory.
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',TMPDIR=str(SCR),MPLCONFIGDIR=str(SCR/'mpl'),XDG_CACHE_HOME=str(SCR/'cache'))
for p in [SCR/'mpl',SCR/'cache']:p.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch,nibabel as nib
from scipy import ndimage as ndi
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from types import SimpleNamespace
from src_eagle.backbone import KeyExtractor
from audit.eagle_e1.residual_head import ResidualHead
from src2.utils import resolve_path
from torch import nn
from torch.nn import functional as F
from open_clip.timm_model import TimmModel
from timm.layers import Format

# Select the exact upstream vendored helper definitions without invoking the
# wrapper's Drive-resident provenance reader. Bodies are not rewritten.
vendor_path=ROOT/'src_eagle/vendor/modules.py'
vendor_tree=ast.parse(vendor_path.read_text())
vendor_names={'norm','tensor_correlation','sample','super_perm','CorrespondenceLoss'}
vendor_nodes=[n for n in vendor_tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in vendor_names]
assert {n.name for n in vendor_nodes}==vendor_names
vendor_ns=dict(torch=torch,nn=nn,F=F,np=np,__name__='round24_amended_vendor')
exec(compile(ast.Module(body=vendor_nodes,type_ignores=[]),str(vendor_path),'exec'),vendor_ns)
CorrespondenceLoss=vendor_ns['CorrespondenceLoss'];norm=vendor_ns['norm'];tensor_corr=vendor_ns['tensor_correlation'];_vendor_sample=vendor_ns['sample'];super_perm=vendor_ns['super_perm']
def sample(t,coords):
 if t.device.type!='mps':return _vendor_sample(t,coords)
 return _vendor_sample(t.cpu(),coords.cpu()).to(t.device)

# Build only the exact frozen visual tower from the local OpenCLIP checkpoint.
# The text tower is unused for key extraction; its Hugging Face config is not
# locally cached, so the standard whole-model loader cannot run offline.
import src_eagle.backbone as eagle_backbone
class VisualOnly(nn.Module):
 def __init__(self,visual):super().__init__();self.visual=visual
def load_local_visual(cfg):
 folder=Path(cfg['paths']['backbone_folder']);spec=json.loads((folder/'open_clip_config.json').read_text());mc=spec['model_cfg'];vc=mc['vision_cfg']
 visual=TimmModel(vc['timm_model_name'],embed_dim=mc['embed_dim'],image_size=vc['image_size'],pool=vc.get('timm_pool',''),proj=vc.get('timm_proj','linear'),pretrained=False)
 checkpoint=torch.load(folder/'open_clip_pytorch_model.bin',map_location='cpu',mmap=True,weights_only=True)
 visual_state={k[len('visual.'):]:v for k,v in checkpoint.items() if k.startswith('visual.')}
 result=visual.load_state_dict(visual_state,strict=True)
 assert not result.missing_keys and not result.unexpected_keys
 trunk=visual.trunk;trunk.dynamic_img_size=True;trunk.patch_embed.strict_img_size=False;trunk.patch_embed.flatten=False;trunk.patch_embed.output_fmt=Format.NHWC
 return VisualOnly(visual)
eagle_backbone.load_backbone=load_local_visual

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def gate(u):
 free=shutil.disk_usage(SCR).free/2**30
 with (AUD/'FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps(dict(unit=u,free_GiB=free,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
 if free<15:raise RuntimeError('STOP below15GiB')
 return free
assert sha(AUD/'DECLARED.md')==(AUD/'DECLARED.sha256').read_text().split()[0]
assert sha(AUD/'DECLARED_AMENDMENT_1.md')==(AUD/'DECLARED_AMENDMENT_1.sha256').read_text().split()[0]
# Pull only frozen preprocessing functions, verbatim, without importing that script's top-level runner.
seg=ROOT/'audit/final_pipeline_n3/segment_ct.py';ns={'np':np,'torch':torch,'F':torch.nn.functional,'ndi':ndi,'TF':TF,'InterpolationMode':InterpolationMode,'MEAN':(.48145466,.4578275,.40821073),'STD':(.26862954,.26130258,.27577711)}
for name in ['body_box','crop_image','image_tensor']:
 node=next(n for n in ast.parse(seg.read_text()).body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[node],type_ignores=[]),str(seg),'exec'),ns)
body_box,crop_image,image_tensor=(ns[k] for k in ['body_box','crop_image','image_tensor'])
geo=ROOT/'audit/round13/geometry.py';node=next(n for n in ast.parse(geo.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='to_canonical');exec(compile(ast.Module(body=[node],type_ignores=[]),str(geo),'exec'),globals())
# This preflight uses the local Round 16/17 feature caches and declared local
# image archive only; avoid traversing unrelated earlier audit trees.
folds=json.loads((Path.home()/'stego_scratch/round16_v2/fold_membership.json').read_text())['folds'];train=sorted(set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())-set(folds['0']))
B=Path.home()/'stego_scratch/round16_v2/features_third';BM=json.loads((ROOT/'audit/round16/stageA_v2/final_evidence/FEATURE_CACHE_MANIFEST.json').read_text())
ROI=Path.home()/'stego_scratch/round17/roi_features';RM=json.loads((ROOT/'audit/round17/ROI_EXTRACTION_MANIFEST.json').read_text())
rows={r['case_id']:r for r in json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in train}
# Stat-only online flag check before hashing/reading.
for p in [ROOT/'external_data/amos22/amos22.zip',B/'ALL_DEV_CASES.json',Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin']:
 assert not (p.stat().st_flags&0x40000000),f'ONLINE_ONLY {p}'
# Frozen token descriptors, ordered by case and row; no labels.
data={};all_meta={};source_hashes={};samecase_stats={}
for arm,base in [('W',B),('R',ROI)]:
 gate('load fold0 neighbor descriptors '+arm);desc=[];keys=[]
 for c in train:
  gate(f'neighbor descriptor cache {arm} {c}')
  if arm=='W':
   mp=base/(c+'.json');fp=base/(c+'.npy');m=json.loads(mp.read_text());expected=BM['cases'][c]['output_sha256'][fp.name]
  else:
   mp=base/(c+'.json');fp=base/(c+'.npy');m=json.loads(mp.read_text());expected=m['hashes'][fp.name];assert sha(mp)==RM['receipts'][mp.name]
  assert not mp.stat().st_flags&0x40000000 and not fp.stat().st_flags&0x40000000
  assert sha(fp)==expected
  x=np.load(fp,mmap_mode='r');z=np.asarray(m['z_indices'],dtype=int);assert len(x)==len(z)
  if arm=='W':
   zs=z.tolist();all_meta[c]={'z':zs,'boxes':m['boxes']}
  else:assert z.tolist()==all_meta[c]['z']
  # Exact neighbour descriptor: normalize mean of already L2-normalized patches.
  q=np.asarray(x,dtype=np.float32).mean(1);q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-12)
  for j in range(len(x)):desc.append(q[j]);keys.append((c,int(z[j]),j))
  source_hashes[str(fp)]=sha(fp);source_hashes[str(mp)]=sha(mp)
 Q=np.asarray(desc,np.float32);sim=Q@Q.T;np.fill_diagonal(sim,-np.inf)
 # Per-anchor stable order: similarity desc, then case ID, then z, then row.
 top30=[]
 for i,(c,z,row) in enumerate(keys):
  elig=[j for j,k in enumerate(keys) if k[0]!=c]
  order=sorted(elig,key=lambda j:(-float(sim[i,j]),keys[j][0],keys[j][1],keys[j][2]))[:30]
  top30.append(order)
 samecase_stats[arm]=dict(anchor_slice_count=len(keys),original_rule_same_case_fraction_top30=0.0,original_rule_same_case_fraction_sample_first7=0.0,corrected_candidate_same_case_fraction=0.0,neighbor_method='L2(normalized mean B12 patch token), cosine, stable similarity/case/z/row ordering')
 # Original unfiltered top30 must include same-case candidates: derive before excluding.
 old30=0;old7=0;old_sampled=0;old_rng=np.random.default_rng(0)
 for i,(c,z,row) in enumerate(keys):
  order=sorted((j for j in range(len(keys)) if j!=i),key=lambda j:(-float(sim[i,j]),keys[j][0],keys[j][1],keys[j][2]))[:30]
  old30+=sum(keys[j][0]==c for j in order);old7+=sum(keys[j][0]==c for j in order[:7])
  old_sampled+=int(keys[order[int(old_rng.integers(0,7))]][0]==c)
 samecase_stats[arm]['original_rule_same_case_fraction_top30']=old30/(len(keys)*30)
 samecase_stats[arm]['original_rule_same_case_fraction_sample_first7']=old7/(len(keys)*7)
 samecase_stats[arm]['original_rule_random_sample_same_case_fraction_seed0']=old_sampled/len(keys)
 samecase_stats[arm]['corrected_candidate_same_case_fraction']=0.0
 # Cache the exact top30 indices per arm to select 8 fixed anchors.
 data[arm]=dict(X={c:np.load((B if arm=='W' else ROI)/(c+'.npy'),mmap_mode='r') for c in train},meta=all_meta,keys=keys,top30=top30,desc=Q)
# Need case metadata for the image archive. Only DEV image members are allowed.
allowed={r['source_zip_member'] for r in rows.values()};zorig=zipfile.ZipFile.open
def zipguard(self,name,*a,**kw):
 mem=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
 if Path(self.filename).name=='amos22.zip' and mem not in allowed:raise PermissionError('archive member denied: '+mem)
 return zorig(self,name,*a,**kw)
zipfile.ZipFile.open=zipguard
archive=ROOT/'external_data/amos22/amos22.zip';slice_cache={};
arms_to_run=['R'] if (AUD/'PREFLIGHT_W.json').exists() else ['W','R']
with zipfile.ZipFile(archive) as zf:
 for arm in arms_to_run:
  # Choose first eight sorted train cases, first available every-third z row; positive partner from top seven among all other cases.
  model=data[arm];anchor_global=[]
  for c in train:
   ix=next((i for i,k in enumerate(model['keys']) if k[0]==c),None)
   if ix is not None:anchor_global.append(ix)
   if len(anchor_global)==8:break
  assert len(anchor_global)==8
  rng=np.random.default_rng(0);pairs=[]
  for gi in anchor_global:
   partner_i=int(model['top30'][gi][rng.integers(0,7)]);pairs.append((gi,partner_i))
  # Produce actual normalized image tensors and match each token row to raw image geometry.
  samples=[]
  for gi,pi in pairs:
   row=[]
   for ii in [gi,pi]:
    c,z,rowid=model['keys'][ii];r=rows[c]
    if (c,z) not in slice_cache:
     gate(f'image-only preflight slice {arm} {c} z{z}')
     blob=zf.read(r['source_zip_member']);member_sha=hashlib.sha256(blob).hexdigest()
     meta_path=(B if arm=='W' else ROI)/(c+'.json');img_meta=json.loads(meta_path.read_text());expected_image=img_meta.get('image_member_sha256',img_meta.get('image_sha256'))
     assert member_sha==expected_image,(c,'image member hash mismatch')
     raw=gzip.decompress(blob);nii=nib.Nifti1Image.from_bytes(raw);vol=to_canonical(nii.get_fdata(dtype=np.float32),r['rule']);hu=vol[z].copy();del vol,nii,raw
     slice_cache[(c,z)]=hu;source_hashes['archive_member:'+r['source_zip_member']]=member_sha
    hu=slice_cache[(c,z)];im=np.clip((hu.astype(np.float32)+150.)/400.,0,1);im=np.rint(im*65535).astype(np.uint16).astype(np.float32)/65535.
    if arm=='W':
     box=all_meta[c]['boxes'][rowid] if 'boxes' in all_meta[c] else json.loads((B/(c+'.json')).read_text())['boxes'][rowid]
     inp=image_tensor(crop_image(im,box),448)
    else:
     rect=json.loads((ROI/(c+'.json')).read_text())['rectangles'][rowid];y,x,h,w=rect;inp=image_tensor(im[y:y+h,x:x+w],448)
    ft=np.asarray(model['X'][c][rowid],np.float32).reshape(28,28,768).transpose(2,0,1).copy()
    row.append(dict(case=c,z=z,row=rowid,image=inp,token=torch.from_numpy(ft)))
   samples.append(row)
  # Head identity gate, exact zero residual and bounded normalization error.
  device='mps' if torch.backends.mps.is_available() else 'cpu';torch.set_num_threads(2);torch.manual_seed(0)
  from importlib import import_module
  cfg=json.loads((ROOT/'src_eagle/configs/ct_seed0_full.json').read_text());cfg['_root']=str(ROOT);cfg['paths']['backbone_folder']=str(Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224');cfg['eagle']['device']=device
  extractor=KeyExtractor(cfg,device=device);head=ResidualHead().to(device);head.eval();init=[];pre_norm_equal=[]
  with torch.no_grad():
   for row in samples:
    for q in row:
     k=extractor(q['image'][None]);t=q['token'][None].to(device);rvec=head.residual(k);pre_norm_equal.append(torch.equal(t+rvec,t));s=head(t,k);delta=float((s-t).abs().max().cpu());init.append(delta)
  # One amended objective helper; only cross-image positive + five random negatives.
  corr_cfg=SimpleNamespace(pointwise=True,zero_clamp=True,stabalize=True,shift_bias=0.,shift_value=3.5,feature_samples=11,neg_samples=5)
  corr=CorrespondenceLoss(corr_cfg);device=torch.device(device)
  def draw_batch(batch):
   rows=[samples[j%8] for j in range(batch)]
   ims_a=torch.stack([q[0]['image'] for q in rows]);ims_p=torch.stack([q[1]['image'] for q in rows])
   ta=torch.stack([q[0]['token'] for q in rows]).to(device);tp=torch.stack([q[1]['token'] for q in rows]).to(device)
   ka=extractor(ims_a);kp=extractor(ims_p);sa=head(ta,ka);sp=head(tp,kp)
   coords1=torch.rand((batch,11,11,2),device=device)*2-1;coords2=torch.rand((batch,11,11,2),device=device)*2-1
   fa=sample(ka,coords1);fp=sample(kp,coords2);ca=sample(sa,coords1);cp=sample(sp,coords2)
   posloss,poscd=corr.helper(fa,fp,ca,cp,POS=True)
   posA=tensor_corr(norm(fa),norm(fp)).detach();old=posA.mean();posA=posA-posA.mean((3,4),keepdim=True);posA=posA-posA.mean()+old;pos_shift=torch.abs(posA.mean()-poscd.mean()-corr_cfg.shift_bias)
   nAs=[];nCs=[];nsh=[];nloss=[];nperms=[]
   for draw in range(5):
    perm=super_perm(batch,torch.device(device));nperms.append(perm.detach().cpu().tolist())
    fn=sample(ka[perm],coords2);cn=sample(sa[perm],coords2);nl,ncd=corr.helper(fa,fn,ca,cn,POS=False)
    negA=tensor_corr(norm(fa),norm(fn)).detach();old=negA.mean();negA=negA-negA.mean((3,4),keepdim=True);negA=negA-negA.mean()+old
    shift=(negA.mean()+ncd.mean()-corr_cfg.shift_bias)*corr_cfg.shift_value
    nAs.append(negA.flatten().cpu().numpy());nCs.append(ncd.flatten().detach().cpu().numpy());nsh.append(float(shift.detach().cpu()));nloss.append(nl.mean())
   return dict(posA=posA.flatten().cpu().numpy(),posC=poscd.flatten().detach().cpu().numpy(),pos_shift=float(pos_shift.detach().cpu()),negA=nAs,negC=nCs,neg_shifts=nsh,negative_permutations=nperms,loss=.1*(.25*posloss.mean()+.63*torch.stack(nloss).mean()))
  # Eight-pair affinity statistics (no labels, no parameter updates).
  torch.manual_seed(0);head.train();stats=draw_batch(8);head.eval()
  def q(x):return [float(y) for y in np.quantile(x,[0,.01,.1,.5,.9,.99,1])]
  def frac(x,s):return float(np.mean(x>s))
  negA=np.concatenate(stats['negA']);negC=np.concatenate(stats['negC']);neg_attr=[frac(a,s) for a,s in zip(stats['negA'],stats['neg_shifts'])]
  affinity=dict(arm=arm,sample_pairs=[dict(anchor=samples[i][0]['case']+':'+str(samples[i][0]['z']),neighbor=samples[i][1]['case']+':'+str(samples[i][1]['z'])) for i in range(8)],teacher_A=dict(positive=q(stats['posA']),negative=q(negA),mean_positive=float(stats['posA'].mean()),mean_negative=float(negA.mean())),student_C=dict(positive=q(stats['posC']),negative=q(negC)),shifts=dict(positive=stats['pos_shift'],negative=stats['neg_shifts']),attractive_fraction=dict(positive=frac(stats['posA'],stats['pos_shift']),negative_per_draw=neg_attr,negative_overall=float(np.mean(neg_attr))),negative_permutations=stats['negative_permutations'],init_gate=dict(pre_normalization_sum_equal_T_bitwise=all(pre_norm_equal),post_normalization_max_abs_difference=max(init),post_normalization_tolerance=1e-6,passed=all(pre_norm_equal) and max(init)<=1e-6),zero_residual_exact=all(pre_norm_equal),normalized_max_abs_error=max(init))
  # Twenty real forward/backward batches, no optimizer.step and no labels.
  head.train();torch.manual_seed(0);started=time.monotonic()
  for it in range(20):
   gate(f'timing {arm} batch{it+1}');b=draw_batch(16);b['loss'].backward();head.zero_grad(set_to_none=True);torch.mps.synchronize() if device.type=='mps' else None
  seconds=time.monotonic()-started
  timing=dict(arm=arm,batches=20,seconds=seconds,seconds_per_batch=seconds/20,device=str(device),backbone_views_per_batch=2,batch_size=16,forward_backward_only=True,optimizer_steps=0,labels_opened=0)
  (AUD/f'PREFLIGHT_{arm}.json').write_text(json.dumps(dict(affinity=affinity,timing=timing),indent=2)+'\n')
  print(json.dumps(dict(arm=arm,timing=timing,positive_A_mean=affinity['teacher_A']['mean_positive'],negative_A_mean=affinity['teacher_A']['mean_negative'],negative_attractive=affinity['attractive_fraction']['negative_overall'])),flush=True)
  extractor.close()
# Save reproducible neighbor-rule fractions and all inputs/hashes.
for p in [ROOT/'audit/round16/stageA_v2/final_evidence/FEATURE_CACHE_MANIFEST.json',ROOT/'audit/round17/ROI_EXTRACTION_MANIFEST.json',ROOT/'audit/round13/HEADER_CENSUS.json',ROOT/'audit/round15/DEVELOPMENT.txt',Path.home()/'stego_scratch/round16_v2/fold_membership.json',Path.home()/'stego_scratch/round16_v2/stageA/scores/index.json',Path.home()/'stego_scratch/round16_v2/stageA/naming/index.json',ROOT/'src_eagle/configs/ct_seed0_full.json',Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin',Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_config.json',ROOT/'src_eagle/backbone.py',vendor_path,ROOT/'audit/eagle_e1/residual_head.py']:
 source_hashes[str(p)]=sha(p)
(AUD/'NEIGHBOR_RULE_MEASUREMENT.json').write_text(json.dumps(samecase_stats,indent=2)+'\n');(AUD/'PREFLIGHT_INPUT_HASHES.json').write_text(json.dumps(source_hashes,indent=2)+'\n')
seconds={a:json.loads((AUD/f'PREFLIGHT_{a}.json').read_text())['timing']['seconds_per_batch'] for a in ['W','R']}
projected=sum(seconds[a]*1000*5 for a in seconds);timing=dict(seconds_per_batch=seconds,fit_batches=1000,folds=5,arms=2,training_projection_hours=projected/3600,excluded_readout_costs='snapshot kmeans/naming/F1 and all-slice inference are unmeasured and must be added before launch',stop_threshold_hours=12,labels_opened=0)
(AUD/'TOTAL_PROJECTION.json').write_text(json.dumps(timing,indent=2)+'\n');print('TOTAL_PROJECTION',json.dumps(timing),flush=True)
