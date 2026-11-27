"""Image-only MPS inference timing at batch 16 for the Round24 readout projection."""
import os, json, time, importlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage as ndi
from torchvision.transforms import functional as TF, InterpolationMode
from timm.layers import Format
from open_clip.timm_model import TimmModel
ROOT=Path(__file__).resolve().parents[2]; H=Path.home(); SCR=H/'stego_scratch/round24'
import sys
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'src'))
from audit.eagle_e1.residual_head import ResidualHead
from src_eagle.backbone import KeyExtractor
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',TMPDIR=str(SCR),MPLCONFIGDIR=str(SCR/'mpl'),XDG_CACHE_HOME=str(SCR/'cache'))

def img_tensor(im):
 t=torch.from_numpy(np.array(im,dtype=np.float32)).unsqueeze(0).repeat(3,1,1)
 t=TF.resize(t,[448,448],interpolation=InterpolationMode.BILINEAR,antialias=True)
 return TF.normalize(t,(.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))
class VisualOnly(nn.Module):
 def __init__(self,visual): super().__init__(); self.visual=visual
def load_local_visual(cfg):
 folder=Path(cfg['paths']['backbone_folder']); spec=json.loads((folder/'open_clip_config.json').read_text()); mc=spec['model_cfg']; vc=mc['vision_cfg']
 visual=TimmModel(vc['timm_model_name'],embed_dim=mc['embed_dim'],image_size=vc['image_size'],pool=vc.get('timm_pool',''),proj=vc.get('timm_proj','linear'),pretrained=False)
 ck=torch.load(folder/'open_clip_pytorch_model.bin',map_location='cpu',mmap=True,weights_only=True)
 state={k[len('visual.'):]:v for k,v in ck.items() if k.startswith('visual.')}; res=visual.load_state_dict(state,strict=True)
 assert not res.missing_keys and not res.unexpected_keys
 tr=visual.trunk; tr.dynamic_img_size=True; tr.patch_embed.strict_img_size=False; tr.patch_embed.flatten=False; tr.patch_embed.output_fmt=Format.NHWC
 return VisualOnly(visual)
importlib.import_module('src_eagle.backbone').load_backbone=load_local_visual
cfg=json.loads((ROOT/'src_eagle/configs/ct_seed0_full.json').read_text()); cfg['_root']=str(ROOT); cfg['paths']['backbone_folder']=str(H/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
device='mps' if torch.backends.mps.is_available() else 'cpu'; torch.set_num_threads(2)
meta_base=H/'stego_scratch/round16_v2/features_third'; roi_base=H/'stego_scratch/round17/roi_features'; cache=SCR/'windowed_everythird'
case=next(p.stem for p in cache.glob('*.npy') if p.is_file()); windows=np.load(cache/f'{case}.npy',mmap_mode='r'); wm=json.loads((meta_base/f'{case}.json').read_text()); rm=json.loads((roi_base/f'{case}.json').read_text())
inputs={}
for arm,meta in [('W',wm),('R',rm)]:
 rows=[]
 for j in range(16):
  im=np.asarray(windows[j],dtype=np.float32)/65535.
  if arm=='W':
   y,x,s=meta['boxes'][j]; crop=np.zeros((s,s),np.float32); h,w=im.shape; ya,xa,yb,xb=max(0,y),max(0,x),min(h,y+s),min(w,x+s); crop[ya-y:yb-y,xa-x:xb-x]=im[ya:yb,xa:xb]; area=crop
  else:
   y,x,h,w=meta['rectangles'][j]; area=im[y:y+h,x:x+w]
  rows.append(img_tensor(area))
 inputs[arm]=torch.stack(rows).to(device)
for arm in ['W','R']:
 ex=KeyExtractor(cfg,device); head=ResidualHead().to(device).eval(); t=torch.zeros((16,768,28,28),device=device); x=inputs[arm]
 with torch.inference_mode():
  _=head(t,ex(x))
  if device=='mps': torch.mps.synchronize()
  start=time.monotonic()
  for _i in range(4): _=head(t,ex(x))
  if device=='mps': torch.mps.synchronize()
 elapsed=time.monotonic()-start
 print(json.dumps({'arm':arm,'images':64,'seconds':elapsed,'seconds_per_image':elapsed/64,'device':device,'batch_size':16,'warmup_images':16,'case':case}),flush=True)
 ex.close()
