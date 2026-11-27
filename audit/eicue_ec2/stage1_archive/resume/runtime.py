from pathlib import Path
import os,sys,json,hashlib,ast,time,datetime,random,subprocess,types,shutil,atexit,tempfile
P=Path(__file__).resolve().parents[1];O=P/'resume';ROOT=Path(json.loads((P/'DECLARATION.json').read_text())['root']);A=ROOT/'audit'
sys.path.insert(0,str(ROOT));sys.dont_write_bytecode=True;tempfile.tempdir=str(O)
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MPLCONFIGDIR=str(O/'mpl'),TORCHINDUCTOR_CACHE_DIR=str(O/'torch_cache'))
INPUTS={};ACCESSES=[]
def sha(q):
 with Path(q).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(n,v):(O/n).write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
def track(q):
 q=Path(q).resolve()
 if q.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(q))
 if str(q) not in INPUTS:INPUTS[str(q)]=sha(q)
 return q
def read(q):return json.loads(track(q).read_text())
def guard(event,args):
 if event in ['socket.connect','socket.getaddrinfo']:raise PermissionError('Experiment network closed')
 if event=='open' and not isinstance(args[0],int):
  q=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2] or 0
  if any(x in str(q) for x in ['/Ground/','/labels/','scoring_masks','external_data']):raise PermissionError('Labels/external data closed '+str(q))
  writing=any(c in mode for c in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
  if writing and not q.is_relative_to(P) and str(q)!='/dev/null':raise PermissionError('Write outside EC2 scratch '+str(q))
  if not writing and q.is_relative_to(ROOT) and q.exists() and q.stat().st_flags&0x40000000:raise PermissionError('ONLINE_ONLY '+str(q))
sys.addaudithook(guard)
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage as ndi
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
torch.set_num_threads(2);threadpool_limits(2)
assert sha(P/'PROTOCOL.md')==read(P/'DECLARATION.json')['protocol_sha256']
assert read(P/'init_checks.json')['passed']
split=read(P/'copied/audit__eagle_e2__split.json');REC={int(k):v for k,v in split['records'].items()};FIT=split['fit_indices'];HELD=split['heldout_indices'];ALL=split['all_indices'];PANEL=split['panel']
assert all(int(REC[i]['patient']) not in [5,6,8,30] for i in ALL)
def selected(q,names,ns):
 tree=ast.parse(track(q).read_text())
 for name in names:
  node=next(n for n in tree.body if getattr(n,'name',None)==name);exec(compile(ast.Module([node],[]),str(q),'exec'),ns)
 return ns
def reuse(name,names,ns=None):return selected(P/'copied'/name.replace('/','__'),names,ns if ns is not None else dict(np=np,torch=torch,F=F,ndi=ndi,eigh=eigh,KMeans=KMeans))
cm=types.ModuleType('common')
for k in ['np','torch','F','ndi','eigh','KMeans','reuse']:setattr(cm,k,globals()[k])
sys.modules['common']=cm
graphs={};exec(compile(track(P/'copied/audit__eicue_ec1__graphs.py').read_text(),'copied_ec1_graphs','exec'),graphs)
# Exact selected-arm body avoids computing undeclared/unused E1/E3 graphs per step.
source=track(P/'copied/audit__eicue_ec1__graphs.py').read_text();tree=ast.parse(source);fn=next(n for n in tree.body if getattr(n,'name',None)=='construct');fn.args.args.append(ast.arg(arg='requested_arm'))
loop=next(n for n in fn.body if isinstance(n,ast.For));loop.iter=ast.List(elts=[ast.Name(id='requested_arm',ctx=ast.Load())],ctx=ast.Load());ast.fix_missing_locations(fn)
exec(compile(ast.Module([fn],[]),'EC2_selected_arm_graph','exec'),graphs);construct=graphs['construct']
headns={};exec(compile(track(P/'copied/audit__eagle_e1__residual_head.py').read_text(),'copied_e1_head','exec'),headns)
class Head(headns['ResidualHead']):
 def __init__(self):
  super().__init__();self.project=torch.nn.Linear(768,768)
 def projected(self,s):return F.normalize(self.project(s.permute(0,2,3,1).reshape(len(s),784,768)),dim=-1).reshape(-1,768)
from src_eagle.reference import CorrespondenceLoss,ObjectNCE
from src_eagle.backbone import KeyExtractor
from src_eagle.data import CTImages
from src_eagle.utils import load_config,setup
from types import SimpleNamespace
masked_nce=selected(A/'eagle_t0/ablation.py',['masked_nce'],dict(torch=torch,F=F))['masked_nce']
def config(seed=0):
 cfg=load_config(track(ROOT/'src_eagle/configs/ct_seed0_full.json'));cfg['seed']=seed
 cfg['paths']['backbone_folder']='/Users/navneetbavineni/.cache/huggingface/hub/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots/9f341de24bfb00180f1b847274256e9b65a3a32e'
 for n in ['open_clip_config.json','open_clip_pytorch_model.bin']:track(Path(cfg['paths']['backbone_folder'])/n)
 return cfg
class Rows:
 def __init__(self,q,scope):
  self.path=Path(q).resolve();self.scope=set(scope);self.seen=set()
  if self.path.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(q))
  self.f=self.path.open('rb');assert np.lib.format.read_magic(self.f)==(1,0)
  self.shape,fort,self.dtype=np.lib.format.read_array_header_1_0(self.f);assert not fort
  self.off=self.f.tell();self.width=int(np.prod(self.shape[1:]))*self.dtype.itemsize;self.f.seek(0)
  ACCESSES.append(dict(kind='header',path=str(self.path),sha256=hashlib.sha256(self.f.read(self.off)).hexdigest()))
 def __getitem__(self,i):
  if isinstance(i,(list,tuple,np.ndarray)):return np.stack([self[int(j)] for j in i])
  i=int(i);assert i in self.scope;self.f.seek(self.off+i*self.width);v=self.f.read(self.width);assert len(v)==self.width
  if i not in self.seen:ACCESSES.append(dict(kind='row',path=str(self.path),index=i,patient=REC[i]['patient'],sha256=hashlib.sha256(v).hexdigest()));self.seen.add(i)
  return np.frombuffer(v,self.dtype).reshape(self.shape[1:]).copy()
class Images(CTImages):
 def __init__(self,cfg):
  self.cfg=cfg;self.records={i:dict(REC[i],image=str(O/'images'/Path(REC[i]['image']).name)) for i in ALL}
 def batch(self,indices,augment=False):
  assert set(indices)<=set(FIT)
  for i in indices:track(self.records[i]['image'])
  return super().batch(indices,augment)
def overlap():
 lines=subprocess.check_output(['ps','-axo','pid=,args='],text=True).splitlines();hits=[]
 for line in lines:
  z=line.strip().split(None,1)
  if len(z)!=2 or int(z[0])==os.getpid():continue
  exe=Path(z[1].split()[0]).name.lower()
  if exe.startswith('python') and any(n in z[1] for n in ['train_segmentation','train_run.py','train_bounded','timing.py','/suite.py']):hits.append(line)
 put('overlap_'+str(os.getpid())+'.json',dict(matches=hits))
 if hits:raise RuntimeError('Overlapping process '+str(hits))
def statehash(model):return [hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for v in model.parameters()]
def exitlog():put('access_'+str(os.getpid())+'.json',dict(inputs=INPUTS,arrays=ACCESSES,label_opens=0))
atexit.register(exitlog)
