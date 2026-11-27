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

OUT=S/'roi_features';OUT.mkdir(exist_ok=True)
with zipfile.ZipFile(R/'external_data/amos22/amos22.zip') as z:
 for ni,r in enumerate(rows):
  c=r['case_id'];receipt=OUT/(c+'.json')
  if receipt.exists():
   saved=json.loads(receipt.read_text())
   assert all(sha(OUT/f)==h for f,h in saved['hashes'].items())
   print('SKIP',c,flush=True);continue
  gate('extract '+c);started=time.monotonic();vol,ih=load_archive_vol(z,r)
  meta=json.loads((Path.home()/'stego_scratch/round16_v2/features_third'/(c+'.json')).read_text())
  assert ih==meta['image_member_sha256'];zs=meta['z_indices'];features=[];rects=[];bodies=[];empty=[]
  for zi in zs:
   gate('extract '+c+' '+str(zi));hu=vol[zi]
   body=ndi.binary_fill_holes(largest(ndi.binary_opening(hu>-500,structure=disk),ndi.generate_binary_structure(2,1)))
   if body.any():
    ys,xs=np.where(body);y0,y1=int(ys.min()),int(ys.max()+1);x0,x1=int(xs.min()),int(xs.max()+1)
    rect=[int(np.floor(y0+.30*(y1-y0))),int(np.floor(x0+.45*(x1-x0))),y1,x1]
   else:rect=[0,0,hu.shape[0],hu.shape[1]]
   y0,x0,y1,x1=rect
   im=np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
   x=image_tensor(im[y0:y1,x0:x1],448)
   with torch.inference_mode():f=F.normalize(net(x[None])[0],dim=1)[0].permute(1,2,0).reshape(784,768).numpy().astype(np.float16)
   assert f.shape==(784,768) and np.isfinite(f).all()
   b=F.adaptive_avg_pool2d(torch.from_numpy(body[y0:y1,x0:x1].astype(np.float32))[None,None],(28,28))[0,0].numpy()>=.5
   features.append(f);rects.append(rect);bodies.append(b.ravel());empty.append(not bool(body.any()))
  hashes={}
  for suffix,data in [('.npy',np.stack(features)),('_body.npy',np.stack(bodies))]:
   gate('save '+c+suffix);p=OUT/(c+suffix);tmp=p.with_suffix(p.suffix+'.partial')
   with tmp.open('wb') as handle:np.save(handle,data)
   os.replace(tmp,p);hashes[p.name]=sha(p)
  dump(receipt,dict(case=c,z_indices=zs,rectangles=rects,empty_body=empty,image_sha256=ih,hashes=hashes,seconds=time.monotonic()-started,labels_opened=0,body_membership='area majority >= 0.5'))
  print('DONE',ni+1,len(rows),c,'seconds',time.monotonic()-started,flush=True)
dump(A/'ROI_EXTRACTION_MANIFEST.json',dict(declaration_sha256=sha(A/'DECLARED.md'),script_sha256=sha(A/'extract_roi.py'),sources=SOURCES,receipts={p.name:sha(p) for p in sorted(OUT.glob('*.json'))},labels_opened=0))
dump(A/'ROI_EXTRACTION_READS.json',sorted(READS))
