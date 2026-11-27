from pathlib import Path
import sys,os,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'audit/p1_training_alignment'))
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
import numpy as np, torch
from torch.nn import functional as F
from src2.utils import load_config,setup,write_json,sha256,labels_closed
from src2.modules import StegoHead,objective
from run_heads import FitStore
from src2.correspondence import prepare_correspondence
from src2.state import capture,restore
from types import SimpleNamespace
TAUS=[.5,.4,.3,.25,.2,.15]
HOLD={'2','18','23','27'};EXCLUDED={'5','6','8','30'}
class Head(StegoHead):
 def __init__(self,arm='C'):
  super().__init__(clean_teacher=True);self.arm=arm
 def forward(self,x):
  if self.arm=='C':return super().forward(x)
  self.dropout(x);z=self.cluster2(self.dropout(x));self.dropout(x)
  return x,z

def config(seed=0):
 c=load_config(ROOT/'src2/configs/train_config.yaml');c['seed']=seed;c['training']['clean_teacher']=True;setup(c);return c

def embedding(m,x,mode):
 if m is None:return x
 if mode=='full_L2':return F.normalize(m(x)[1],dim=1)
 z=m.embed(x)
 return F.normalize(z,dim=1) if mode=='nl_L2' else z

def bad_next(bad,healthy):return 0 if healthy else bad+1

def monitor(m,x,mode):
 from sklearn.cluster import KMeans
 from threadpoolctl import threadpool_limits
 m.eval()
 with torch.random.fork_rng(),torch.no_grad(),threadpool_limits(limits=2):
  torch.manual_seed(104729);z=F.normalize(embedding(m,x,mode),dim=1)
  std=float(z.flatten(2).std(2).mean());means=z.flatten(2).mean(2)
  co=float((means@means.T)[~torch.eye(len(means),dtype=torch.bool)].mean())
  a=z.permute(0,2,3,1).reshape(-1,70).numpy();km=KMeans(n_clusters=8,n_init=3,max_iter=100,tol=1e-4,random_state=104729,algorithm='lloyd').fit(a)
  u=np.bincount(km.labels_,minlength=8)/len(a)
 return dict(code_std=std,cross_image_cosine=co,usage=u.tolist(),entropy=float(-(u[u>0]*np.log(u[u>0])).sum()),healthy=bool(std>.01 and co<.99))

def record_command():
 import datetime,shlex
 with (HERE/'commands.txt').open('a') as f:f.write(datetime.datetime.now().isoformat()+' '+shlex.join([sys.executable,*sys.argv])+'\n')

def verify_protocol():
 assert sha256(HERE/'PROTOCOL.md')==(HERE/'PROTOCOL.sha256').read_text().split()[0]
