from pathlib import Path
import json,hashlib,shutil,os,sys,time,zipfile,ast
out=Path(__file__).resolve().parent;root=out.parents[1];home=Path.home()/'stego_scratch';scratch=home/'round29'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TMPDIR=str(scratch),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
sys.path[:0]=[str(root),str(root/'audit/round24/stageb_v3')]
from infer_heldout import checked,base,sel,maps
import numpy as np,torch
from torch.nn import functional as F
from torchvision.transforms import functional as TF,InterpolationMode
from scipy import ndimage as ndi
torch.set_num_threads(2);torch.set_grad_enabled(False)
def read(p):return json.loads(p.read_text())
def sha(p):
 if p.stat().st_flags&0x40000000:raise RuntimeError('online-only '+str(p))
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):assert sha(p)==h,p
def save(n,obj):
 p=out/n;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(p)
def gate(unit):
 free=shutil.disk_usage(scratch).free/2**30
 with (out/'space.jsonl').open('a') as f:print(json.dumps([time.time(),free,unit]),file=f)
 if free<15 or time.time()-(out/'DECLARED.md').stat().st_mtime>=43200:raise RuntimeError(unit+' resource stop')
check(out/'DECLARED.md',(out/'DECLARED.sha256').read_text().split()[0])
cases=sorted(sel.DEV);fold={c:int(i) for i,v in sel.FOLDS.items() for c in v};ks=(32,48,64)
cache=home/'round16_v2/features_third';ref26=checked(root/'audit/round26/PREDICTION_SEAL_W.json')
cfg=read(root/'src_eagle/configs/ct_seed0_full.json');cfg['paths']['backbone_folder']=str(home/'round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
def model():
 check(Path(cfg['paths']['backbone_folder'])/'open_clip_pytorch_model.bin','52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be')
 return base.load_local_visual(cfg).visual.trunk.cpu().eval().requires_grad_(False)
def token(tr,x):
 return F.normalize(tr.get_intermediate_layers(x,n=1,reshape=True,norm=True)[0],dim=1)
def gridcode(t):
 return F.normalize(torch.from_numpy(np.asarray(t,np.float32)).reshape(len(t),-1,768).transpose(1,2).contiguous(),dim=1).transpose(1,2).contiguous().numpy().reshape(-1,768)
def centers(f,k):
 d=(home/'round26/fits' if k==64 else maps.FIT_ROOT)/f'fold_{f}/W/batch0000'
 p=d/f'K{k}_centers.npy';check(p,read(d/f'K{k}_fit.json')['centers_sha256']);return np.load(p)
def ref(c,k):
 d=home/'round26/predictions/W'/c;p=d/f'K{k}.npz';check(d/'receipt.json',ref26[c]);check(p,read(d/'receipt.json')['files'][str(p)])
 with np.load(p) as z:return z['cluster_ids'][::3].reshape(-1,784)
def volume(ar,c):
 gate('image '+c);assert c in sel.DEV and c not in sel.TEST
 meta,t=base.load_case('W',c,verify_hash=True);m=sel.IMAGE_MEMBER[c];blob=ar.read(m);assert hashlib.sha256(blob).hexdigest()==meta['image_member_sha256']
 with (out/'IMAGE_OPENS.jsonl').open('a') as f:print(json.dumps(dict(case=c,member=m)),file=f)
 v=base.to_canonical(sel.nib.Nifti1Image.from_bytes(sel.gzip.decompress(blob)).get_fdata(dtype=np.float32),sel.HEADER[c]['rule'])
 return meta,t,np.rint(np.clip((v[::3]+150)/400,0,1)*65535).astype(np.uint16)
