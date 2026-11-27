"""Round24 local correspondence-only trainer. No labels are opened."""
import os, sys, json, time, hashlib, ast, shutil, argparse, random, zipfile, gzip
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]; AUD=ROOT/'audit/round24'; HOME=Path.home(); SCR=HOME/'stego_scratch/round24'
SCR.mkdir(parents=True,exist_ok=True)
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(SCR),MPLCONFIGDIR=str(SCR/'mpl'),XDG_CACHE_HOME=str(SCR/'cache'))
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
import numpy as np, nibabel as nib, torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage as ndi
from torchvision.transforms import functional as TF, InterpolationMode
from timm.layers import Format
from open_clip.timm_model import TimmModel
from audit.eagle_e1.residual_head import ResidualHead
import src_eagle.backbone as eagle_backbone
from src_eagle.backbone import KeyExtractor

DECL_HASH='c3f66e864851f86cfba16de48fbedd9d2ae206e16c789affcc5b574736032037'
AMEND_HASH='c7ea01882e7f92d73a137d61014c65b68b3b04632940b110d080251c875d1e3b'
ADD2_HASH='571933fe15b967410418cfb788b972c481c00a46d3a222f3a8c585d7fe41b142'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def gate(unit):
 free=shutil.disk_usage(SCR).free/(2**30)
 with (AUD/'TRAINING_FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps({'unit':unit,'free_GiB':free,'time':time.time()})+'\n')
 if free<15: raise RuntimeError('STOP: scratch free space below 15 GiB')
 return free
def verify_contract():
 assert sha(AUD/'DECLARED.md')==DECL_HASH
 assert sha(AUD/'DECLARED_AMENDMENT_1.md')==AMEND_HASH
 assert sha(AUD/'DECLARED_ADDENDUM_2.md')==ADD2_HASH

def to_canonical(a,rule):
 a=np.asarray(a); n=a.ndim-3; a=a.transpose(list(range(n))+[n+i for i in rule['perm']])
 for j,flip in enumerate(rule['flip']):
  if flip:a=np.flip(a,n+j)
 return np.ascontiguousarray(a)
def body_box(im):
 lab,n=ndi.label(im>.05,structure=np.ones((3,3),dtype=int))
 if n:
  cc=np.bincount(lab.ravel());cc[0]=0;body=ndi.binary_fill_holes(lab==cc.argmax());yy,xx=np.where(body)
  side=int(np.ceil(max(yy.max()-yy.min()+1,xx.max()-xx.min()+1)*1.1)); y0=int(np.floor((yy.min()+yy.max()+1-side)/2));x0=int(np.floor((xx.min()+xx.max()+1-side)/2));return [y0,x0,side]
 return [0,0,max(im.shape)]
def crop(im,box):
 y,x,s=box;h,w=im.shape;out=np.zeros((s,s),np.float32);ya,xa,yb,xb=max(0,y),max(0,x),min(h,y+s),min(w,x+s);out[ya-y:yb-y,xa-x:xb-x]=im[ya:yb,xa:xb];return out
def img_tensor(im):
 t=torch.from_numpy(np.array(im,dtype=np.float32)).unsqueeze(0).repeat(3,1,1)
 t=TF.resize(t,[448,448],interpolation=InterpolationMode.BILINEAR,antialias=True)
 return TF.normalize(t,(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))
class VisualOnly(nn.Module):
 def __init__(self,visual):super().__init__();self.visual=visual
def load_local_visual(cfg):
 folder=Path(cfg['paths']['backbone_folder']); spec=json.loads((folder/'open_clip_config.json').read_text());mc=spec['model_cfg'];vc=mc['vision_cfg']
 visual=TimmModel(vc['timm_model_name'],embed_dim=mc['embed_dim'],image_size=vc['image_size'],pool=vc.get('timm_pool',''),proj=vc.get('timm_proj','linear'),pretrained=False)
 ck=torch.load(folder/'open_clip_pytorch_model.bin',map_location='cpu',mmap=True,weights_only=True)
 state={k[len('visual.'):]:v for k,v in ck.items() if k.startswith('visual.')};res=visual.load_state_dict(state,strict=True)
 if res.missing_keys or res.unexpected_keys:raise RuntimeError(f'visual state mismatch: {res}')
 tr=visual.trunk;tr.dynamic_img_size=True;tr.patch_embed.strict_img_size=False;tr.patch_embed.flatten=False;tr.patch_embed.output_fmt=Format.NHWC
 return VisualOnly(visual)
eagle_backbone.load_backbone=load_local_visual
# Import exact vendor helper definitions from the pinned source; only call helper with amended pairs.
from torch import nn as _nn
vendor=ROOT/'src_eagle/vendor/modules.py'; vtree=ast.parse(vendor.read_text()); wanted={'norm','tensor_correlation','sample','super_perm','CorrespondenceLoss'}
ns={'torch':torch,'nn':nn,'F':F,'np':np,'__name__':'round24_vendor'}
nodes=[n for n in vtree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in wanted]
if {n.name for n in nodes}!=wanted:raise RuntimeError('Correspondence helper functions not found')
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(vendor),'exec'),ns)
Corr=ns['CorrespondenceLoss']; norm=ns['norm']; tensor_corr=ns['tensor_correlation']; vsample=ns['sample']; super_perm=ns['super_perm']
def sample(x,c):
 if x.device.type=='mps':return vsample(x.cpu(),c.cpu()).to(x.device)
 return vsample(x,c)

# Freeze exact inputs and indices.
records=json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records']; header={r['case_id']:r for r in records}
DEV=(ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split(); folds=json.loads((HOME/'stego_scratch/round16_v2/fold_membership.json').read_text())['folds']
B=HOME/'stego_scratch/round16_v2/features_third'; R=HOME/'stego_scratch/round17/roi_features'; BM=json.loads((ROOT/'audit/round16/stageA_v2/final_evidence/FEATURE_CACHE_MANIFEST.json').read_text()); RM=json.loads((ROOT/'audit/round17/ROI_EXTRACTION_MANIFEST.json').read_text())
IMAGE_CACHE=SCR/'windowed_everythird';IMAGE_CACHE.mkdir(exist_ok=True)

def load_case(arm,case,verify_hash=True):
 base=B if arm=='W' else R
 mp=base/f'{case}.json'; fp=base/f'{case}.npy'
 if mp.stat().st_flags&0x40000000 or fp.stat().st_flags&0x40000000:raise RuntimeError('Online-only feature input: '+str(fp))
 meta=json.loads(mp.read_text()); arr=np.load(fp,mmap_mode='r',allow_pickle=False)
 if arm=='W': expected=BM['cases'][case]['output_sha256'][fp.name]
 else:
  if sha(mp)!=RM['receipts'][mp.name]:raise RuntimeError('ROI metadata hash mismatch '+case)
  expected=meta['hashes'][fp.name]
 if verify_hash and sha(fp)!=expected:raise RuntimeError('Feature cache hash mismatch '+case)
 if arr.dtype!=np.float16 or arr.shape!=(len(meta['z_indices']),784,768):raise RuntimeError('Unexpected cached feature geometry '+case)
 return meta,arr

def ensure_windowed(case,meta):
 dst=IMAGE_CACHE/f'{case}.npy'; hp=header[case]['image_path']; rec=header[case]
 if dst.exists():
  if dst.stat().st_flags&0x40000000:raise RuntimeError('Image cache online-only '+case)
  return np.load(dst,mmap_mode='r',allow_pickle=False)
 gate('extract image cache '+case)
 expected=meta.get('image_member_sha256',meta.get('image_sha256'))
 path=Path(hp)
 if path.exists() and not (path.stat().st_flags&0x40000000):
  source_sha=sha(path)
  if expected and source_sha!=expected:raise RuntimeError(f'Image checksum mismatch {case}: {source_sha} != {expected}')
  img=nib.load(str(path)); raw_data=img.get_fdata(dtype=np.float32); del img
 else:
  # Local archive fallback only. Refuse every member other than this DEV image.
  member=rec['source_zip_member']
  if case not in DEV or not (member.startswith('amos22/imagesTr/') or member.startswith('amos22/imagesVa/')) or '/labels' in member or member.startswith('labels') or Path(member).name != case+'.nii.gz':
   raise PermissionError('Archive member is not an authorized DEV image: '+member)
  archive=ROOT/'external_data/amos22/amos22.zip'
  if not archive.exists() or archive.stat().st_flags&0x40000000:raise RuntimeError('Local image archive unavailable')
  with zipfile.ZipFile(archive,'r') as zf:
   blob=zf.read(member)
  source_sha=hashlib.sha256(blob).hexdigest()
  if expected and source_sha!=expected:raise RuntimeError(f'Archive image checksum mismatch {case}: {source_sha} != {expected}')
  raw=gzip.decompress(blob);img=nib.Nifti1Image.from_bytes(raw);raw_data=img.get_fdata(dtype=np.float32);del img,blob,raw
 vol=to_canonical(raw_data,rec['rule']);del raw_data
 if vol.ndim!=3 or tuple(vol.shape)!=(len(range(vol.shape[0])),512,512):raise RuntimeError('Unexpected canonical image geometry '+case)
 z=np.asarray(meta['z_indices'],dtype=int)
 if len(z)!=len(meta['boxes'] if 'boxes' in meta else meta['rectangles']) or np.max(z)>=vol.shape[0]:raise RuntimeError('Cache/image slice ordering mismatch '+case)
 hu=vol[z].astype(np.float32);win=np.clip((hu+150.)/400.,0,1);q=np.rint(win*65535).astype(np.uint16);del vol,hu,win
 tmp=dst.with_suffix('.npy.tmp')
 with tmp.open('wb') as f:np.save(f,q,allow_pickle=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,dst)
 return np.load(dst,mmap_mode='r',allow_pickle=False)

class FoldData:
 def __init__(self,arm,fold,seed):
  self.arm=arm; self.fold=fold; self.seed=seed
  hold=set(folds[str(fold)]);self.cases=sorted(set(DEV)-hold)
  self.data={};self.items=[];self.keys=[];desc=[]
  for c in self.cases:
   meta,x=load_case(arm,c);window=ensure_windowed(c,meta)
   self.data[c]=(meta,x,window)
   z=meta['z_indices']
   for row,zz in enumerate(z):
    idx=len(self.items);self.items.append((c,row,int(zz)))
    self.keys.append((c,int(zz),row))
    v=np.asarray(x[row],dtype=np.float32).mean(0);v/=max(float(np.linalg.norm(v)),1e-12);desc.append(v)
  Q=np.asarray(desc,dtype=np.float32); sims=Q@Q.T; n=len(self.items)
  case_codes={c:i for i,c in enumerate(sorted(self.cases))}; cc=np.asarray([case_codes[k[0]] for k in self.keys]); zvals=np.asarray([k[1] for k in self.keys]); rowvals=np.asarray([k[2] for k in self.keys])
  self.neighbors=np.empty((n,30),np.int32)
  for i in range(n):
   elig=np.flatnonzero(cc!=cc[i]); order=np.lexsort((rowvals[elig],zvals[elig],cc[elig],-sims[i,elig]))[:30];self.neighbors[i]=elig[order]
  del sims,Q,desc
  self.rng=np.random.default_rng(seed)
 def sample_batch(self,batch):
  anchors=self.rng.integers(0,len(self.items),size=batch); partners=np.asarray([self.neighbors[i,self.rng.integers(0,7)] for i in anchors],dtype=np.int64)
  return anchors,partners
 def inputs_features(self,indices):
  ims=[];ts=[]
  for idx in indices:
   case,row,z=self.items[int(idx)];meta,x,windows=self.data[case];im=np.asarray(windows[row],dtype=np.float32)/65535.
   if self.arm=='W':area=crop(im,meta['boxes'][row])
   else:
    y,xx,h,w=meta['rectangles'][row];area=im[y:y+h,xx:xx+w]
   ims.append(img_tensor(area));ts.append(np.asarray(x[row],dtype=np.float32).reshape(28,28,768).transpose(2,0,1).copy())
  return torch.stack(ims),torch.from_numpy(np.stack(ts))

def train_batches(arm,fold,seed,batches=20):
 verify_contract();free=gate(f'begin timing/training {arm} fold{fold}')
 print(json.dumps({'event':'begin','arm':arm,'fold':fold,'seed':seed,'free_GiB':free,'device_mps_available':torch.backends.mps.is_available()}),flush=True)
 torch.set_num_threads(2);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 device='mps' if torch.backends.mps.is_available() else 'cpu'
 cfg=json.loads((ROOT/'src_eagle/configs/ct_seed0_full.json').read_text());cfg['_root']=str(ROOT);cfg['paths']['backbone_folder']=str(HOME/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
 extractor=KeyExtractor(cfg,device=device);model=ResidualHead().to(device);opt=torch.optim.Adam(model.parameters(),lr=5e-4)
 params=type('P',(),{'pointwise':True,'zero_clamp':True,'stabalize':True,'shift_bias':0.,'shift_value':3.5,'feature_samples':11,'neg_samples':5})()
 corr=Corr(params);data=FoldData(arm,fold,seed);run=SCR/'runs'/f'{arm}_seed{seed}'/f'fold_{fold}';run.mkdir(parents=True,exist_ok=True)
 log=run/'train.jsonl';start=time.monotonic();loss_values=[]
 with log.open('a') as fp:
  for batch in range(1,batches+1):
   gate(f'{arm} fold{fold} optimizer batch{batch}')
   ai,pi=data.sample_batch(16);ia,ta=data.inputs_features(ai);ip,tp=data.inputs_features(pi);ia=ia.to(device);ip=ip.to(device);ta=ta.to(device);tp=tp.to(device)
   model.train();ka=extractor(ia);kp=extractor(ip);sa=model(ta,ka);sp=model(tp,kp)
   c1=torch.rand((16,11,11,2),device=device)*2-1;c2=torch.rand((16,11,11,2),device=device)*2-1
   fa=sample(ka,c1);fp_=sample(kp,c2);ca=sample(sa,c1);cp=sample(sp,c2)
   pos,_=corr.helper(fa,fp_,ca,cp,POS=True)
   neg=[]
   for draw in range(5):
    perm=super_perm(16,torch.device(device));fn=sample(ka[perm],c2);cn=sample(sa[perm],c2);nloss,_=corr.helper(fa,fn,ca,cn,POS=False);neg.append(nloss.mean())
   loss=.1*(.25*pos.mean()+.63*torch.stack(neg).mean())
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
   opt.zero_grad(set_to_none=True);loss.backward()
   if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise RuntimeError('Nonfinite gradients')
   opt.step();loss_values.append(float(loss.detach().cpu()))
   row={'batch':batch,'loss':loss_values[-1],'loss_pos':float(pos.mean().detach().cpu()),'loss_neg':float(torch.stack(neg).mean().detach().cpu()),'labels_opened':0}
   fp.write(json.dumps(row)+'\n');fp.flush()
   if batch in (1,5,10,20,batches) or batch%100==0:
    if device=='mps':torch.mps.synchronize()
    print(json.dumps({'event':'progress',**row,'elapsed_s':time.monotonic()-start,'device':device}),flush=True)
  ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'batch':batches,'seed':seed,'fold':fold,'arm':arm,'device':device,'labels_opened':0,'declaration_sha256':DECL_HASH,'amendment_sha256':AMEND_HASH,'addendum2_sha256':ADD2_HASH}
  dst=run/f'partial_batch{batches:04d}.pt';tmp=dst.with_suffix('.tmp');gate(f'save checkpoint {arm} fold{fold} batch{batches}')
  torch.save(ck,tmp);os.replace(tmp,dst)
  rec={'arm':arm,'fold':fold,'seed':seed,'batches':batches,'seconds':time.monotonic()-start,'seconds_per_batch':(time.monotonic()-start)/batches,'device':device,'checkpoint':str(dst),'checkpoint_sha256':sha(dst),'labels_opened':0,'loss_first':loss_values[0],'loss_last':loss_values[-1]}
  (run/f'partial_batch{batches:04d}.json').write_text(json.dumps(rec,indent=2)+'\n')
 extractor.close();return rec

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=['W','R'],required=True);p.add_argument('--fold',type=int,default=0);p.add_argument('--seed',type=int,default=0);p.add_argument('--batches',type=int,default=20);a=p.parse_args()
 r=train_batches(a.arm,a.fold,a.seed,a.batches);print('FINAL',json.dumps(r),flush=True)
