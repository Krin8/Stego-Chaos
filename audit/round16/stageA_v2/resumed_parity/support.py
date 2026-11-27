import os,sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;PARENT=OUT.parent;ROOT=PARENT.parents[2];SCR=Path.home()/'stego_scratch/round16_v2'
sys.dont_write_bytecode=True
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(SCR),MPLCONFIGDIR=str(SCR/'mpl'),XDG_CACHE_HOME=str(SCR/'cache'),HF_HOME=str(Path.home()/'.cache/huggingface'))
sys.path[:0]=[str(PARENT),str(ROOT/'src')]
import json,hashlib,shutil,time,datetime
READS=set()
def guard(event,args):
 if event=='socket.connect':raise PermissionError('Network forbidden')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];writing=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if writing:
   if not(p.is_relative_to(OUT) or p.is_relative_to(SCR) or str(p)=='/dev/null'):raise PermissionError('write outside new outputs '+str(p))
  else:
   s=str(p).lower()
   if '/ground/' in s or '/labels' in s or 'scoring_masks' in s or p.name.endswith(('_scores.json','_labels.npy')):raise PermissionError('label input forbidden '+str(p))
   if p.exists() and getattr(p.stat(),'st_flags',0)&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
   READS.add(str(p))
sys.addaudithook(guard)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30
 with (OUT/'space.jsonl').open('a') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'unit':unit,'free_GiB':free})+'\n')
 if free<15:raise RuntimeError('STOP below15GiB')
 return free
def dump(name,x):
 gate('write '+name);(OUT/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def frozen(name):
 n=ROOT/'audit/naming';m=json.loads((n/'stageA_manifest.json').read_text());p=n/name
 assert sha(p)==m['output_sha256'][name],str(p)
 return p
