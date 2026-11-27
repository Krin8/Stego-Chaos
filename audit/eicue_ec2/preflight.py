"""Label-closed EC2 initialization gate. No optimizer or raw image hydration."""
import os,sys,ast,json,hashlib,datetime,types
from pathlib import Path
P=Path(__file__).resolve().parent
D=json.loads((P/'DECLARATION.json').read_text());ROOT=Path(D['root'])
os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR=str(P/'mpl'))
sys.dont_write_bytecode=True
ACCESS=[];HASHES={}
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def guard(event,args):
 if event in ('socket.connect','socket.getaddrinfo'):raise PermissionError('Network forbidden')
 if event=='open' and not isinstance(args[0],int):
  q=Path(os.fsdecode(args[0])).resolve();mode=args[1] or '';flags=args[2] or 0
  if any(x in str(q) for x in ['/Ground/','/labels/','scoring_masks','external_data']):raise PermissionError('Labels closed '+str(q))
  write=any(x in mode for x in 'wax+') or flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
  if write and not q.is_relative_to(P) and str(q)!='/dev/null':raise PermissionError('Write outside scratch '+str(q))
  if not write and q.is_relative_to(ROOT) and q.exists() and q.stat().st_flags&0x40000000:raise PermissionError('ONLINE_ONLY '+str(q))
sys.addaudithook(guard)
import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage as ndi
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
torch.set_num_threads(2);threadpool_limits(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def track(q):
 q=Path(q);q=q if q.is_absolute() else ROOT/q
 if q.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(q))
 if str(q) not in HASHES:HASHES[str(q)]=sha(q)
 return q
def read(q):return json.loads(track(q).read_text())
def save(q,x):(P/q).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
assert sha(P/'PROTOCOL.md')==D['protocol_sha256']
def reuse(name,names,ns=None):
 q=P/'copied'/name.replace('/','__');track(q)
 ns=ns if ns is not None else dict(np=np,torch=torch,F=F,ndi=ndi,eigh=eigh,KMeans=KMeans)
 tree=ast.parse(q.read_text())
 for name in names:
  node=next(x for x in tree.body if getattr(x,'name',None)==name);exec(compile(ast.Module(body=[node],type_ignores=[]),str(q),'exec'),ns)
 return ns
# Execute the copied graph module with a deliberately minimal label-closed common module.
c=types.ModuleType('common')
for key in ['np','torch','F','ndi','eigh','KMeans','reuse']:setattr(c,key,globals()[key])
sys.modules['common']=c
graphfile=track(P/'copied/audit__eicue_ec1__graphs.py');g={};exec(compile(graphfile.read_text(),str(graphfile),'exec'),g)
headfile=track(P/'copied/audit__eagle_e1__residual_head.py');hns={};exec(compile(headfile.read_text(),str(headfile),'exec'),hns);Head=hns['ResidualHead']
plan=read('audit/eagle_diag/feature_plan.json');rec=read('audit/naming/image_records.json');lookup={i:j for j,i in enumerate(plan['extraction_ids'])}
fixed=read('audit/eicue_ec1/generation_summary.json')['fixed_rows'];ids=[plan['anchors'][j] for j in fixed]
assert len(ids)==8 and all(rec[i]['split']=='train' and int(rec[i]['patient']) not in [5,6,8,30] for i in ids)
cfg=read('src_eagle/configs/ct_seed0_full.json');sigma=read('audit/eagle_gate0/calibration.json')['sigma_rgb']
seal=read('audit/eicue_ec1/stage_a_seal.json');cq=track('audit/eicue_ec1/cues.npz');assert HASHES[str(cq)]==seal['outputs']['cues.npz']
with np.load(cq,allow_pickle=False) as z:old={a:z[a] for a in ['E0','E2']}
class Rows:
 def __init__(self,name):
  self.path=ROOT/name
  if self.path.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(self.path))
  self.f=self.path.open('rb');v=np.lib.format.read_magic(self.f);assert v==(1,0)
  self.shape,fort,self.dtype=np.lib.format.read_array_header_1_0(self.f);assert not fort
  self.off=self.f.tell();self.width=int(np.prod(self.shape[1:]))*self.dtype.itemsize
  self.f.seek(0);header=self.f.read(self.off);ACCESS.append(dict(kind='header',path=str(self.path),sha256=hashlib.sha256(header).hexdigest(),shape=list(self.shape),dtype=str(self.dtype)))
 def row(self,j,i):
  assert i in ids
  self.f.seek(self.off+j*self.width);b=self.f.read(self.width);assert len(b)==self.width
  ACCESS.append(dict(kind='row',path=str(self.path),row=j,image_index=i,patient=rec[i]['patient'],sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
  return np.frombuffer(b,self.dtype).reshape(self.shape[1:]).copy()
tokens=Rows('audit/improve/B2_448_features.npy');images=Rows('audit/eagle_diag/sample_images.npy');keys=Rows('audit/eagle_diag/sample_keys.npy')
results=[];cue_results=[];counts=[]
for seed in [0,1]:
 torch.manual_seed(seed);head=Head().eval();project=torch.nn.Linear(768,768).eval()
 counts.append(dict(seed=seed,residual_parameters=sum(v.numel() for v in head.parameters()),projection_parameters=sum(v.numel() for v in project.parameters())))
 for row,i in zip(fixed,ids):
  raw=tokens.row(i,i);im=images.row(lookup[i],i);kk=keys.row(lookup[i],i)
  assert raw.size==784*768 and kk.size==784*2304,(raw.shape,kk.shape)
  t=F.normalize(torch.from_numpy(raw.reshape(28,28,768)).permute(2,0,1)[None],dim=1)
  k=torch.from_numpy(kk.reshape(28,28,2304)).permute(2,0,1)[None].float()
  with torch.inference_mode():
   residual=head.residual(k);pre=t+residual;s=head(t,k)
  rr=float(residual.abs().max());mx=float((s-t).abs().max());bit=torch.equal(pre.view(torch.int32),t.view(torch.int32))
  results.append(dict(seed=seed,row=row,index=i,patient=rec[i]['patient'],residual_max=rr,pre_sum_bitwise=bit,normalized_max_abs=mx,passed=rr==0 and bit and mx<=1e-6))
  # Control verifies the exact old producer on identical raw tokens; head path uses actual S.
  control=g['construct'](g['norm'](raw.reshape(784,768)),im,cfg['preprocessing'],sigma)
  actual=g['construct'](s[0].permute(1,2,0).reshape(784,768).numpy(),im,cfg['preprocessing'],sigma)
  for arm in ['E0','E2']:
   a=actual[arm]['grid'];b=old[arm][row];reference=control[arm]['grid']
   cue_results.append(dict(seed=seed,row=row,index=i,patient=rec[i]['patient'],arm=arm,reference_bitwise=bool(np.array_equal(reference,b)),head_bitwise=bool(np.array_equal(a,b)),mismatched_pixels=int((a!=b).sum()),ari=float(adjusted_rand_score(a.ravel(),b.ravel())),k=actual[arm]['k']))
  save('init_checks_partial.json',dict(head=results,cues=cue_results,parameters=counts,label_opens=0,optimizer_steps=0))
  print('checked',seed,row,i,[(x['arm'],x['head_bitwise'],x['ari']) for x in cue_results[-2:]],flush=True)
passed=all(x['passed'] for x in results) and all(x['head_bitwise'] and x['reference_bitwise'] for x in cue_results)
save('init_checks.json',dict(passed=passed,head=results,cues=cue_results,parameters=counts,label_opens=0,optimizer_steps=0))
save('input_access.json',dict(utc=stamp(),files=HASHES,array_reads=ACCESS,label_opens=0,original_validation_reads=0))
print('INIT GATE', 'PASS' if passed else 'FAIL',flush=True)
if not passed:raise SystemExit(2)
