"""Gate g: eight local raw CHAOS training slices against sealed B2 features."""
import os,sys
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode=True
from pathlib import Path
import json,ast,hashlib,shutil,time
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent;SCR=Path.home()/'stego_scratch/round16_v2';T=time.monotonic()
os.environ.update(TMPDIR=str(SCR),MPLCONFIGDIR=str(SCR/'mpl'),XDG_CACHE_HOME=str(SCR/'cache'),HF_HOME=str(Path.home()/'.cache/huggingface'))
sys.path[:0]=[str(ROOT/'src')]
READS=set()
def guard(event,args):
 if event=='socket.connect':raise PermissionError('network forbidden')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];writing=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if writing:
   if not(p.is_relative_to(OUT) or p.is_relative_to(SCR) or str(p)=='/dev/null'):raise PermissionError('write outside new outputs '+str(p))
  else:
   s=str(p).lower()
   if '/ground/' in s or '/labels' in s or 'scoring_masks' in s or p.name.endswith('_scores.json'):raise PermissionError('label/score input forbidden '+str(p))
   if p.exists() and getattr(p.stat(),'st_flags',0)&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
   READS.add(str(p))
sys.addaudithook(guard)
import numpy as np,torch,pydicom
import torch.nn.functional as F
from scipy import ndimage as ndi
from PIL import Image
from torchvision.transforms import functional as TF,InterpolationMode
from chaos_preprocessing import MEAN,STD,normalize_pixels
from types import SimpleNamespace
torch.set_num_threads(4);torch.manual_seed(20260930)
from frozen_reuse import REUSED,source_block
source=ROOT/'audit/final_pipeline/segment_ct.py';tree=ast.parse(source.read_text())
for name in ['body_box','crop_image','image_tensor']:
 node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);source_block(source,node.lineno,node.end_lineno,name);exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),globals())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
rr=json.loads((ROOT/'audit/naming/image_records.json').read_text());chosen=[]
for i,r in enumerate(rr):
 if r['split']!='train':continue
 paths=[Path(r[k]) for k in ['dicom','image']]
 if all(p.exists() and not(p.stat().st_flags&0x40000000) for p in paths):chosen.append(i)
 if len(chosen)==8:break
assert len(chosen)==8
weights=Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/open_clip_pytorch_model.bin';wh=sha(weights);assert wh=='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be'
import open_clip
orig=open_clip.create_model_and_transforms
open_clip.create_model_and_transforms=lambda *a,**kw:orig(*a,**{**kw,'pretrained':str(weights)})
from modules import BiomedCLIPFeaturizer
net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False)
features=np.load(ROOT/'audit/improve/B2_448_features.npy',mmap_mode='r');result=[];input_hashes={str(weights):wh}
for i in chosen:
 free=shutil.disk_usage(SCR).free/2**30
 if free<15:raise RuntimeError('STOP below15GiB')
 r=rr[i];ds=pydicom.dcmread(r['dicom']);hu=ds.pixel_array.astype(np.float32)*float(getattr(ds,'RescaleSlope',1))+float(getattr(ds,'RescaleIntercept',0));im=np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
 with Image.open(r['image']) as x:png=np.asarray(x,np.float32)/65535.
 box,_=body_box(im);cropped=crop_image(im,box);x=image_tensor(cropped,448)
 alt=F.interpolate(torch.from_numpy(np.asarray(cropped,np.float32))[None,None].repeat(1,3,1,1),(448,448),mode='bilinear',align_corners=False,antialias=True)[0];alt=(alt-torch.tensor(MEAN)[:,None,None])/torch.tensor(STD)[:,None,None]
 with torch.inference_mode():f=F.normalize(net(x[None])[0],dim=1)[0].permute(1,2,0).reshape(784,768).numpy()
 q=f.astype(np.float16);ref=features[i].astype(np.float16)
 rec={'image_index':i,'stem':r['stem'],'patient':r['patient'],'window_equals_saved_png':bool(np.array_equal(im,png)),'crop_box_equal':box==r['box'],'resize_wrapper_bitwise_equal':bool(torch.equal(x,alt)),'max_abs_fp16_difference':float(np.max(np.abs(q.astype(np.float32)-ref.astype(np.float32)))),'features_fp16_bitwise_equal':bool(np.array_equal(q,ref)),'free_GiB':free};result.append(rec)
 for k in ['image','dicom']:input_hashes[r[k]]=sha(r[k])
 print('FEATURE_PARITY',json.dumps(rec),flush=True)
passed=all(v['window_equals_saved_png'] and v['crop_box_equal'] and v['resize_wrapper_bitwise_equal'] and v['features_fp16_bitwise_equal'] for v in result)
o={'test':'g','pass':passed,'selection':'first8 training rows with both raw DICOM and PNG local (filesystem flags); no labels','rows':result,'seconds':time.monotonic()-T,'source_reuse':REUSED,'input_sha256':input_hashes,'label_opens':0,'producer':str(Path(__file__))}
(OUT/'FEATURE_PARITY.json').write_text(json.dumps(o,indent=2)+'\n');(OUT/'FEATURE_PARITY_READS.json').write_text(json.dumps(sorted(READS),indent=2)+'\n')
if not passed:raise RuntimeError('STOP gate g: frozen feature parity failed; no rerun permitted')
print('PASS g',time.monotonic()-T,flush=True)
