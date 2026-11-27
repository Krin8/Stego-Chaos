"""Read-only input scope and explicit train-row gate, derived from eagle_fix/common.py."""
import ast,atexit,datetime,hashlib,json,os,sys,tempfile,stat
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1];sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR=str(OUT/'mpl'),TOKENIZERS_PARALLELISM='false')
tempfile.tempdir=str(OUT);INPUTS={};READS=set();ALLOW_TRAIN_CONTAINER=False

def resident(p):
 p=Path(p)
 if getattr(p.stat(),'st_flags',0)&0x40000000:raise RuntimeError('ONLINE_ONLY: '+str(p))
 return p

def guard(event,args):
 if event in ('socket.connect','socket.getaddrinfo'):raise PermissionError('No network')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2] or 0
  writing=any(c in mode for c in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
  if writing:
   if not p.is_relative_to(OUT) and str(p)!='/dev/null':raise PermissionError('Write outside EC1: '+str(p))
  elif p.is_relative_to(ROOT):
   if '/val/labels/' in str(p) or 'external_data' in p.parts or 'Ground' in p.parts or ('scoring_masks' in p.name and not ALLOW_TRAIN_CONTAINER):raise PermissionError('Labels/external inputs closed: '+str(p))
   if p.exists():resident(p)
   READS.add(str(p.relative_to(ROOT)))
 if event in ('os.rename','os.remove','os.rmdir'):
  for x in args[:2] if event=='os.rename' else args[:1]:
   if not Path(x).resolve().is_relative_to(OUT):raise PermissionError('Mutation outside EC1')
sys.addaudithook(guard)
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
torch.set_num_threads(2);threadpool_limits(2)
def sha(p):
 h=hashlib.sha256()
 with resident(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def track(n):
 p=Path(n);p=p if p.is_absolute() else ROOT/p;p=resident(p)
 INPUTS[str(p)]=dict(size=p.stat().st_size,sha256=sha(p));return p
def read(n):return json.loads(track(n).read_text())
def save(n,x):
 with (OUT/n).open('x') as f:json.dump(x,f,indent=2,allow_nan=False,default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item() if isinstance(a,np.generic) else str(a));f.write('\n')
def reuse(n,names,ns=None):
 p=track(n);tree=ast.parse(p.read_text());ns=ns if ns is not None else dict(np=np,torch=torch,F=F,ndi=ndi,eigh=eigh,KMeans=KMeans)
 for name in names:
  node=next(x for x in tree.body if getattr(x,'name',None)==name);exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),ns)
 return ns
assert sha(OUT/'PROTOCOL.md')==(OUT/'PROTOCOL.sha256').read_text().strip()
def finish():
 n=Path(sys.argv[0]).stem+'_reads.json';p=OUT/n
 if not p.exists():save(n,dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),inputs=INPUTS,read_files=sorted(READS)))
atexit.register(finish)
