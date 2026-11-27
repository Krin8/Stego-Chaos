"""Frozen MRI protocol helpers; all writable artifacts stay under audit/mri."""
import os,sys,json,hashlib,datetime,ast
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
sys.dont_write_bytecode=True
os.environ.setdefault('HF_HOME',str(Path.home()/'.cache/huggingface'))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR=str(OUT/'mpl'),XDG_CACHE_HOME=str(OUT/'.cache'))
import tempfile
tempfile.tempdir=str(OUT)
sys.path.insert(0,str(ROOT))
import numpy as np,torch,pydicom
import torch.nn.functional as F
from scipy import ndimage as ndi
from PIL import Image
from torchvision.transforms import functional as TF,InterpolationMode
torch.set_num_threads(2)
MEAN=[.48145466,.4578275,.40821073];STD=[.26862954,.26130258,.27577711]
OBJECTS=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air']
ORGANS=['liver','right_kidney','left_kidney','spleen'];CODES=[63,126,189,252]
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
# Copy only pure CT spatial/filter functions verbatim, without module side effects.
SOURCE=ROOT/'audit/final_pipeline_n3/segment_ct.py'
_names={'crop_image','image_tensor','inverse_grid','resize224','largest','guided','distances'}
_tree=ast.parse(SOURCE.read_text());_nodes=[n for n in _tree.body if isinstance(n,ast.FunctionDef) and n.name in _names]
exec(compile(ast.Module(body=_nodes,type_ignores=[]),str(SOURCE),'exec'),globals())

def guard(stage):
 reads=set();blocked=[]
 def hook(event,args):
  if event=='socket.connect':raise PermissionError('Network forbidden')
  if event!='open' or isinstance(args[0],int):return
  path=Path(os.fsdecode(args[0])).absolute();name=str(path);mode=args[1];flags=args[2]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if writing:
   if not path.is_relative_to(OUT) and name!='/dev/null':raise PermissionError('Write outside audit/mri: '+name)
  else:
   if stage=='A' and any(x in name for x in ['/Ground/','/labels/','/masks/','phase0_label','phase0_summary','phase0_ledger','phase0.log','/overlays/','scoring_masks']):
    blocked.append(name);raise PermissionError('Stage A labels closed: '+name)
   if name.startswith(str(ROOT)):reads.add(name)
 sys.addaudithook(hook)
 return reads,blocked

def normalize(path):
 ds=pydicom.dcmread(path);a=ds.pixel_array.astype(np.float32)
 if ds.Modality!='MR' or 'OutPhase' in str(path):raise ValueError('Eligible MR only')
 if not np.isfinite(a).all():raise ValueError('Nonfinite MRI')
 # Otsu histogram on stored MRI pixels, 256 bins; fixed independent of labels.
 yy,xx=np.mgrid[-3:4,-3:4];disk=xx*xx+yy*yy<=9
 if a.max()==a.min():return np.zeros_like(a),np.zeros_like(a,bool),[0,0,max(a.shape)],dict(constant=True,empty_body=True,low=float(a.min()),high=float(a.max()),otsu=float(a.min()))
 hist,edges=np.histogram(a,bins=256);mid=(edges[:-1]+edges[1:])/2
 w1=np.cumsum(hist);w2=np.cumsum(hist[::-1])[::-1];m1=np.cumsum(hist*mid)/np.maximum(w1,1);m2=(np.cumsum((hist*mid)[::-1])/np.maximum(w2[::-1],1))[::-1]
 between=w1[:-1]*w2[1:]*(m1[:-1]-m2[1:])**2;t=float(mid[:-1][np.argmax(between)])
 body=ndi.binary_fill_holes(largest(ndi.binary_opening(a>t,structure=disk),np.ones((3,3),int)))
 ys,xs=np.where(body)
 if not len(ys):return np.zeros_like(a),body,[0,0,max(a.shape)],dict(constant=False,empty_body=True,low=0.,high=0.,otsu=t)
 lo,hi=np.percentile(a[body],[1,99.9]);constant=bool(hi<=lo)
 im=np.zeros_like(a) if constant else np.clip((a-lo)/(hi-lo),0,1).astype(np.float32)
 side=int(np.ceil(max(ys.max()-ys.min()+1,xs.max()-xs.min()+1)*1.1));box=[int(np.floor((ys.min()+ys.max()+1-side)/2)),int(np.floor((xs.min()+xs.max()+1-side)/2)),side]
 return im,body,box,dict(constant=constant,empty_body=False,low=float(lo),high=float(hi),otsu=t)

def geometry(body,box):
 ys,xs=np.where(body);y0,x0,side=box;gy,gx=np.mgrid[:28,:28];cy=y0+(gy.ravel()+.5)*side/28-.5;cx=x0+(gx.ravel()+.5)*side/28-.5
 geom=np.zeros((784,3),np.float32);xy=np.stack([cx,cy],1).astype(np.float32)
 if not len(ys):return geom,xy,[0,0,body.shape[0]-1,body.shape[1]-1]
 # Area weights are native body pixels inside each patch footprint.
 for j in range(784):
  row,col=divmod(j,28);ya=max(0,int(np.ceil(y0+row*side/28-.5)));yb=min(body.shape[0],int(np.ceil(y0+(row+1)*side/28-.5)));xa=max(0,int(np.ceil(x0+col*side/28-.5)));xb=min(body.shape[1],int(np.ceil(x0+(col+1)*side/28-.5)))
  iy,ix=int(np.floor(cy[j]+.5)),int(np.floor(cx[j]+.5))
  if 0<=iy<body.shape[0] and 0<=ix<body.shape[1] and body[iy,ix]:
   area=body[ya:yb,xa:xb].sum();geom[j]=[area,(cx[j]-xs.min())/max(1,xs.max()-xs.min()),(cy[j]-ys.min())/max(1,ys.max()-ys.min())]
 return geom,xy,[int(ys.min()),int(xs.min()),int(ys.max()),int(xs.max())]

def select_n2(sums):
 stats=[]
 for c,(area,x,y) in enumerate(sums):stats.append(dict(cluster=c,area=float(area),x=float(x/area) if area else None,y=float(y/area) if area else None))
 pool=[v for v in stats if v['area']>0]
 liver=[v for v in pool if v['x']<.5 and v['y']<.5];li=max(liver,key=lambda v:(v['area'],-v['cluster']))['cluster'] if liver else None
 spleen=[v for v in pool if v['cluster']!=li and v['x']>.5 and v['y']>.5];sp=max(spleen,key=lambda v:(v['area'],-v['cluster']))['cluster'] if spleen else None
 kidney=[v for v in pool if v['cluster'] not in (li,sp) and v['y']>.5];ki=min(kidney,key=lambda v:((v['x']-.5)**2+(v['y']-.75)**2,v['cluster']))['cluster'] if kidney else None
 return dict(liver=li,spleen=sp,kidney=ki),stats

def side_components(mask,bbox,keep_largest):
 lab,n=ndi.label(mask,np.ones((3,3),int));out=[np.zeros_like(mask,bool),np.zeros_like(mask,bool)];groups=[[],[]];mid=(bbox[1]+bbox[3])/2
 for i in range(1,n+1):
  ys,xs=np.where(lab==i);side=0 if xs.mean()<mid else 1;groups[side].append((len(xs),i))
 for side in (0,1):
  chosen=sorted(groups[side],key=lambda v:(-v[0],v[1]));chosen=chosen[:1] if keep_largest else chosen
  for _,i in chosen:out[side]|=lab==i
 return out

def finish(mask):
 mask=ndi.binary_fill_holes(mask);yy,xx=np.mgrid[-3:4,-3:4]
 return ndi.binary_closing(np.pad(mask,3),structure=xx*xx+yy*yy<=9)[3:-3,3:-3]

def predict(f,im,r,centers,temp,n3):
 d=distances(f,centers);raw=d.argmin(1).reshape(28,28).astype(np.uint8)
 w=np.exp(-(d-d.min(1,keepdims=True))/temp);w/=w.sum(1,keepdims=True)
 out={kind:np.zeros((4,*im.shape),np.uint8) for kind in ('hard','soft_f1','hard_f1')}
 for organ in ('liver','spleen','kidney'):
  c=n3[organ]
  if c is None or r['flags']['constant'] or r['flags']['empty_body']:continue
  hard=inverse_grid((raw==c).astype(np.float32),r,'nearest',0)>=.5
  soft=inverse_grid(w[:,c].reshape(28,28),r,'bilinear',0)
  masks={'hard':hard,'soft_f1':guided(im,soft)>=.5,'hard_f1':guided(im,hard.astype(np.float32))>=.5}
  for kind,mask in masks.items():
   if organ=='kidney':
    pieces=side_components(mask,r['body_bbox'],kind!='hard')
    for idx,p in zip((1,2),pieces):out[kind][idx]=finish(p) if kind!='hard' else p
   else:
    idx=0 if organ=='liver' else 3;out[kind][idx]=finish(largest(mask,np.ones((3,3),int))) if kind!='hard' else mask
 return raw,out
