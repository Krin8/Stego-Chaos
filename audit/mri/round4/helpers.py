import os,sys,json,hashlib,datetime,importlib.util,tempfile
from pathlib import Path
OUT=Path(__file__).resolve().parent;BASE=OUT.parent;ROOT=BASE.parents[1]
sys.dont_write_bytecode=True
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR=str(OUT/'mpl'),XDG_CACHE_HOME=str(OUT/'.cache'))
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('primary_mri',BASE/'common.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
p.OUT=OUT;tempfile.tempdir=str(OUT);os.environ.update(MPLCONFIGDIR=str(OUT/'mpl'),XDG_CACHE_HOME=str(OUT/'.cache'))
import numpy as np,torch
from PIL import Image
from scipy import ndimage as ndi
from src2.metrics import counts,scores
read=p.read;sha=p.sha;stamp=p.stamp;dump=p.dump
ORGANS=['liver','right_kidney','left_kidney','spleen','kidney'];CODES=[63,126,189,252]
def guard(stage='diagnostic'):
 reads=set()
 def hook(ev,args):
  if ev=='socket.connect':raise PermissionError('Offline only')
  if ev!='open' or isinstance(args[0],int):return
  path=Path(os.fsdecode(args[0])).resolve();name=str(path);mode=args[1];flags=args[2]
  write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if write and not path.is_relative_to(OUT) and name!='/dev/null':raise PermissionError('Forbidden write '+name)
  if not write:
   if stage=='A' and (any(x in name for x in ['/Ground/','/labels/','/masks/','phase0_label','phase0_summary','phase0_ledger','/overlays/']) or (any(x in name for x in ['scores.json','diagnostics.json','probe_scores','patient_stats','grid_ceilings.json','crop_retention.json','ROUND3.md']))):raise PermissionError('Stage A forbidden labels/results '+name)
   if path.is_relative_to(ROOT):reads.add(name)
 sys.addaudithook(hook);return reads

def target(y,organ):return np.isin(y,[126,189]) if organ=='kidney' else y==dict(zip(ORGANS,CODES+[0]))[organ]
def summarize(rows):
 out={}
 for metric in ('iou','dice'):
  a=np.array([v[metric] for v in rows]);out[metric]=dict(mean=float(a.mean()),std=float(a.std(ddof=1)) if len(a)>1 else 0.,min=float(a.min()),max=float(a.max()))
 return out

def finalize(acc):
 rows=[]
 for patient,c in sorted(acc.items(),key=lambda a:int(a[0])):
  v=scores(c);rows.append(dict(patient=patient,iou=v['liver_iou'],dice=v['liver_dice'],counts=np.asarray(c).tolist()))
 return dict(patients=rows,summary=summarize(rows))
def refine(field,im,r,organ):
 mask=p.guided(im,field)>=.5
 if 'kidney' in organ:
  a,b=p.side_components(mask,r['body_bbox'],True);a,b=p.finish(a),p.finish(b)
  return a if organ=='right_kidney' else b if organ=='left_kidney' else a|b
 return p.finish(p.largest(mask,np.ones((3,3),int)))
def subset_f1(weights,subset,im,r,organ):
 if not subset or r['flags']['constant'] or r['flags']['empty_body']:return np.zeros_like(im,bool)
 field=p.inverse_grid(weights[:,subset].sum(1).reshape(28,28),r,'bilinear',0)
 return refine(field,im,r,organ)
def subset_optimal(tp,fp,total):
 k=len(tp);n=1<<k;t=np.zeros(n);f=np.zeros(n)
 for c in range(k):
  s=1<<c;t[s:2*s]=t[:s]+tp[c];f[s:2*s]=f[:s]+fp[c]
 iou=np.divide(t,total+f,out=np.zeros_like(t),where=(total+f)>0);best=int(iou.argmax())
 return [c for c in range(k) if best>>c&1]
def subset_stats(tp,fp,total,subset):
 t=int(tp[subset].sum()) if subset else 0;f=int(fp[subset].sum()) if subset else 0
 return dict(precision=t/max(1,t+f),recall=t/max(1,total),iou=t/max(1,total+f),dice=2*t/max(1,total+t+f),organ_pixels=t,predicted_pixels=t+f)
