from pathlib import Path
import os,sys,json,hashlib,datetime,tempfile,ast
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];MRI=ROOT/'audit/mri'
sys.dont_write_bytecode=True
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR=str(OUT/'mpl'),XDG_CACHE_HOME=str(OUT/'.cache'))
os.environ.setdefault('HF_HOME',str(Path.home()/'.cache/huggingface'));tempfile.tempdir=str(OUT)
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src'))
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def dump(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)
def guard(labels=False):
 reads=[]
 def hook(ev,args):
  if ev=='socket.connect':raise PermissionError('No network in experiments')
  if ev=='open' and not isinstance(args[0],int):
   p=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3];write=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
   if write and not p.is_relative_to(OUT) and str(p)!='/dev/null':raise PermissionError('Forbidden write '+str(p))
   if not write and p.is_relative_to(ROOT):
    islabel=any(s in str(p).lower() for s in ['/ground/','/labels/','/masks/','scoring_masks','phase0_label','results.json','summary.json'])
    if islabel and not labels:raise PermissionError('Labels closed: '+str(p))
    reads.append(dict(path=str(p),label=islabel,time=now()))
  if ev in ['os.rename','os.remove','os.rmdir','os.mkdir']:
   for v in (args[:2] if ev=='os.rename' else args[:1]):
    p=Path(os.fsdecode(v)).resolve()
    if not p.is_relative_to(OUT) and not (ev=='os.mkdir' and p.exists()):raise PermissionError('Forbidden mutation '+str(p))
 sys.addaudithook(hook);return reads
import numpy as np,torch,pydicom
import torch.nn.functional as F
from scipy import ndimage as ndi
from PIL import Image
from torchvision.transforms import functional as TF,InterpolationMode
from chaos_preprocessing import MEAN,STD,read_image,file_sha256
torch.set_num_threads(2)
PROVENANCE={}
def reuse(path,names):
 tree=ast.parse(Path(path).read_text())
 for name in names:
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),globals());PROVENANCE[name]=dict(file=str(path),line=node.lineno,source_sha256=sha(path))
reuse(ROOT/'audit/final_pipeline_n3/segment_ct.py',['body_box','crop_image','image_tensor','inverse_grid','resize224','largest','guided','contract','load_plane','distances','predict_features'])
reuse(MRI/'common.py',['normalize','geometry','finish','side_components','select_n2'])
reuse(MRI/'round3/mask_rule.py',['repaired_body','normalize_repaired'])
