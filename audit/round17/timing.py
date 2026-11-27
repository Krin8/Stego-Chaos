import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
R=Path('/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO'); A=R/'audit/round17'; S=Path.home()/'stego_scratch/round17'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(S),MPLCONFIGDIR=str(S/'mpl'))
import json,hashlib,shutil,datetime,time,ast,zipfile,gzip
READS=set()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def gate(unit):
 f=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as out:out.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,free_GiB=f))+'\n')
 if f<15:raise RuntimeError('STOP free<15GiB')
def guard(event,args):
 if event=='socket.connect':raise PermissionError('network forbidden')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if write:
   if not(p.is_relative_to(A) or p.is_relative_to(S) or str(p)=='/dev/null'):raise PermissionError('write outside Round17 '+str(p))
  else:
   if p.exists() and p.stat().st_flags&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
   if any(t in str(p).lower() for t in ['/labelstr/','/labelsva/','scoring_masks','/ground/']):raise PermissionError('label path blocked')
   READS.add(str(p))
sys.addaudithook(guard)
import numpy as np,torch,nibabel as nib
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from torchvision.transforms import functional as TF,InterpolationMode
from types import SimpleNamespace
sys.path.insert(0,str(R/'src'))
from chaos_preprocessing import normalize_pixels,MEAN,STD
from nibabel.orientations import io_orientation,ornt_transform,apply_orientation
CANONICAL_ORIENTATION=np.array([[2,1],[1,-1],[0,-1]],float)
SOURCES={}
def reuse(path,names):
 source=path.read_text();SOURCES[str(path)]=sha(path)
 for n in ast.parse(source).body:
  if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names:exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),globals())
reuse(R/'audit/final_pipeline_n3/segment_ct.py',['image_tensor','largest'])
reuse(R/'audit/round13/geometry.py',['to_canonical'])
reuse(R/'audit/round16/stageA_support/stageA_run.py',['load_archive_vol'])
sha_bytes=lambda b:hashlib.sha256(b).hexdigest()
dev=set((R/'audit/round15/DEVELOPMENT.txt').read_text().split());test=set((R/'audit/round15/TEST.txt').read_text().split());assert not dev&test
rows=sorted([r for r in json.loads((R/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in dev],key=lambda r:r['case_id'])
assert len(rows)==128
allowed={r['source_zip_member'] for r in rows}|{'amos22/dataset.json'}
original=zipfile.ZipFile.open
def zipguard(self,name,mode='r',*a,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name)
 if Path(self.filename).name=='amos22.zip' and member not in allowed:raise PermissionError('forbidden archive member '+member)
 return original(self,name,mode,*a,**kw)
zipfile.ZipFile.open=zipguard
gate('model')
weights=Path.home()/'stego_scratch/round16/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
assert sha(weights/'open_clip_pytorch_model.bin')=='52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be'
# Execute the frozen class verbatim; __file__ points at a local source copy so its own local config/weight path uses the existing offline directory.
reuse(R/'src/modules.py',['BiomedCLIPFeaturizer'])
__file__=str(weights.parent/'modules.py')
torch.set_num_threads(4);torch.set_grad_enabled(False);torch.manual_seed(20260930)
net=BiomedCLIPFeaturizer(70,SimpleNamespace(projection_type=None,dropout=False,use_text_prompts=False)).cpu().eval().requires_grad_(False)
yy,xx=np.mgrid[-5:6,-5:6];disk=xx*xx+yy*yy<=25
result=[];started=time.monotonic()
with zipfile.ZipFile(R/'external_data/amos22/amos22.zip') as z:
 dictionary=json.loads(z.read('amos22/dataset.json'));dump(A/'ARCHIVE_LABEL_DICTIONARY.json',dictionary['labels'])
 for r in rows:
  gate('timing decode '+r['case_id']);begin=time.monotonic();vol,ih=load_archive_vol(z,r);decode=time.monotonic()-begin
  for zi in range(0,len(vol),3):
   gate('timing '+r['case_id']+' '+str(zi));ts=time.monotonic();hu=vol[zi]
   body=ndi.binary_fill_holes(largest(ndi.binary_opening(hu>-500,structure=disk),ndi.generate_binary_structure(2,1)))
   if body.any():
    ys,xs=np.where(body);y0,y1=int(ys.min()),int(ys.max()+1);x0,x1=int(xs.min()),int(xs.max()+1)
    rect=[int(np.floor(y0+.30*(y1-y0))),int(np.floor(x0+.45*(x1-x0))),y1,x1]
   else:rect=[0,0,hu.shape[0],hu.shape[1]]
   im=np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
   y0,x0,y1,x1=rect;x=image_tensor(im[y0:y1,x0:x1],448)
   with torch.inference_mode():feat=F.normalize(net(x[None])[0],dim=1)[0].permute(1,2,0).reshape(784,768).numpy().astype(np.float16)
   assert feat.shape==(784,768) and np.isfinite(feat).all()
   result.append(dict(case=r['case_id'],z=zi,roi=rect,seconds=time.monotonic()-ts,image_sha256=ih,decode_seconds=decode if zi==0 else 0,empty_body=not bool(body.any())))
   print('TIMED',len(result),result[-1]['seconds'],flush=True)
   if len(result)==20:break
  if len(result)==20:break
elapsed=time.monotonic()-started;ns=6768;projection=elapsed/20*ns
dump(A/'ROI_TIMING.json',dict(seconds=elapsed,slices=20,total_slices=ns,projected_seconds=projection,projected_hours=projection/3600,gate_pass=projection<=10800,records=result,source_sha256=SOURCES,weight_sha256=sha(weights/'open_clip_pytorch_model.bin'),labels_opened=0))
dump(A/'TIMING_READS.json',sorted(READS))
print('PROJECTED_HOURS',projection/3600,flush=True)
