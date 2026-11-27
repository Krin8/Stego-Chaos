"""Gate E2 isolation and exact inherited functions; no earlier file is written."""
from pathlib import Path
import os,sys,json,hashlib,ast,struct,zlib,time,datetime,random,subprocess
P=Path(__file__).resolve().parent;ROOT=P.parents[1];A=ROOT/'audit';PF=P/'preflight'
sys.path[:0]=[str(ROOT),str(P),str(P/'copied')]
sys.dont_write_bytecode=True
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(P/'mpl'),TORCHINDUCTOR_CACHE_DIR=str(P/'torch_cache'),TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',VECLIB_MAXIMUM_THREADS='2')
import tempfile
tempfile.tempdir=str(P)
import numpy as np
import torch
from scipy import ndimage as nd
from torch.nn import functional as F
torch.set_num_threads(2)
def read(q):return json.loads(Path(q).read_text())
def put(q,v):
 q=Path(q);assert q.resolve().is_relative_to(P)
 q.write_text(json.dumps(v,indent=1,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
def sha(q):
 with Path(q).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(event,**kw):
 with (P/'access.jsonl').open('a') as f:f.write(json.dumps(dict(utc=stamp(),pid=os.getpid(),event=event,**kw))+'\n')
def verify(q,want):
 got=sha(q)
 if got!=want:raise ValueError(f'SHA mismatch {q}: {got} != {want}')
 return got
def seal(q):
 q=Path(q);q.with_suffix('.sha256').write_text(sha(q)+'  '+q.name+'\n')
def track(q,want=None):
 q=Path(q).resolve()
 if q not in INPUTS:
  if getattr(q.stat(),'st_flags',0)&0x40000000:raise FileNotFoundError('Online-only: '+str(q))
  h=sha(q)
  if want and h!=want:raise ValueError('SHA mismatch '+str(q))
  INPUTS[q]=h;log('input',path=str(q),sha256=h)
 return q
INPUTS={};SPLIT=read(P/'split.json');REC={int(k):v for k,v in SPLIT['records'].items()};FIT=SPLIT['fit_indices'];HELD=SPLIT['heldout_indices'];ALL=SPLIT['all_indices'];PANEL=SPLIT['panel'];TAUS=[.5,.4,.3,.25,.2,.15,.1]
verify(P/'PROTOCOL.md',(P/'PROTOCOL.sha256').read_text().split()[0])
FITPAT=SPLIT['fit_patients'];HELDPAT=SPLIT['heldout_patients'];ALLOWED=set(ALL)
# Guard content paths. Label array opens require a dedicated scoring capability below.
LABEL_ALLOWED=False
TEACHER_NAMES={f'{i:04d}.npz' for i in FIT}
def guard(event,args):
 if event=='socket.connect':raise PermissionError('Gate E2 no network')
 if event=='open' and not isinstance(args[0],int):
  q=str(args[0]);low=q.lower()
  if any(x in q for x in ['/Ground/','/labels/','scoring_masks']):
   if not LABEL_ALLOWED or not q.endswith('scoring_masks_224.npy'):raise PermissionError('Label access closed: '+q)
  if '/val/images/' in q:raise PermissionError('Original validation images excluded')
  if ('eagle_r4/grid/' in q or 'eagle_gate1h/train_predictions/' in q) and Path(q).name not in TEACHER_NAMES:raise PermissionError('Heldout teacher excluded: '+q)
sys.addaudithook(guard)

def function(q,name,ns):
 q=track(q);node=next(n for n in ast.parse(q.read_text()).body if getattr(n,'name',None)==name)
 exec(compile(ast.Module([node],[]),str(q),'exec'),ns);return ns[name]
# Exact copied readout/refinement functions, without original module top-level execution.
ns=dict(np=np,torch=torch,F=F,nd=nd,Path=Path,struct=struct,zlib=zlib,track=track)
for name in ['image','inverse','guided','disk','finish']:function(P/'copied/inherited.py',name,ns)
image,inverse,guided,finish=[ns[x] for x in ['image','inverse','guided','finish']]
naming=read(track(A/'naming/inductive_s0_naming.json'));temp=naming['temperature']
ns2=dict(np=np,F=F,temp=temp)
for name in ['patch','medoids','soft']:function(P/'copied/preflight_panel.py',name,ns2)
patch,medoids,soft=[ns2[x] for x in ['patch','medoids','soft']]
from residual_head import ResidualHead
from src_eagle.utils import load_config,setup
from src_eagle.backbone import KeyExtractor
from src_eagle.data import CTImages

def config(seed=0):
 cfg=load_config(track(ROOT/'src_eagle/configs/ct_seed0_full.json'));cfg['seed']=seed
 return cfg
class Images(CTImages):
 def __init__(self,cfg,scope):
  self.cfg=cfg;self.records=REC;self.scope=set(scope)
 def batch(self,indices,augment=False):
  assert set(map(int,indices))<=self.scope
  for i in indices:track(REC[int(i)]['image'])
  return super().batch(indices,augment)
class Rows:
 """Header and explicitly approved contiguous row reads; no excluded payload access."""
 def __init__(self,path,scope,source_rows=None):
  self.path=Path(path).resolve();self.scope=set(scope);self.map=source_rows;self.seen=set()
  if getattr(self.path.stat(),'st_flags',0)&0x40000000:raise FileNotFoundError('Online-only '+str(path))
  self.fp=self.path.open('rb',buffering=0)
  version=np.lib.format.read_magic(self.fp)
  assert version==(1,0)
  self.shape,self.fortran,self.dtype=np.lib.format.read_array_header_1_0(self.fp);assert not self.fortran
  self.offset=self.fp.tell();self.n=int(np.prod(self.shape[1:]))*self.dtype.itemsize
  self.fp.seek(0);raw=self.fp.read(self.offset);log('array_header',path=str(self.path),bytes=self.offset,sha256=hashlib.sha256(raw).hexdigest())
 def __getitem__(self,i):
  if isinstance(i,(list,tuple,np.ndarray)):return np.stack([self[int(j)] for j in i])
  i=int(i);assert i in self.scope
  j=self.map[i] if self.map is not None else i;off=self.offset+j*self.n
  self.fp.seek(off);raw=self.fp.read(self.n);assert len(raw)==self.n
  if i not in self.seen:
   log('array_row',path=str(self.path),index=i,source_row=j,patient=REC[i]['patient'],offset=off,bytes=self.n,sha256=hashlib.sha256(raw).hexdigest());self.seen.add(i)
  return np.frombuffer(raw,self.dtype).reshape(self.shape[1:]).copy()
def token(a,i):return F.normalize(torch.from_numpy(a[i]).reshape(28,28,768).permute(2,0,1)[None],dim=1)
def flat(t):return t[0].permute(1,2,0).reshape(784,768).numpy()
TAKE=np.arange(224)*512//224
def pack(m):return np.packbits(m[np.ix_(TAKE,TAKE)])
def statehash(m):return [hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for v in m.parameters()]
def overlap():
 rows=subprocess.check_output(['ps','-axo','pid=,args='],text=True).splitlines();hits=[]
 for l in rows:
  v=l.strip().split(None,1)
  if len(v)!=2 or int(v[0])==os.getpid():continue
  exe=Path(v[1].split(None,1)[0]).name.lower()
  if exe.startswith('python') and any(x in v[1] for x in ['train_segmentation','/trainer.py','/train_bounded.py','/train.py','eagle_e1/training/suite.py','eagle_e2/train_run.py']):hits.append(l)
 log('overlap',matches=hits)
 if hits:raise RuntimeError('Other training processes: '+str(hits))
