"""Round13 read/write/network audit; install before scientific imports."""
import atexit, datetime, hashlib, json, os, sys
from pathlib import Path
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def install(name,allowed_images=()):
 sys.dont_write_bytecode=True
 os.environ.update(PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR=str(OUT/'mpl'),XDG_CACHE_HOME=str(OUT/'.cache'),TMPDIR=str(OUT))
 allowed={str(Path(p).resolve()) for p in allowed_images};reads={};blocked=[];started=stamp()
 def hook(event,args):
  if event in ('socket.connect','socket.getaddrinfo'):raise PermissionError('Round13 network forbidden')
  if event=='open' and not isinstance(args[0],int):
   p=Path(os.fsdecode(args[0])).resolve();s=str(p);mode,flags=args[1:3]
   write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
   if write:
    if not p.is_relative_to(OUT) and s!='/dev/null':raise PermissionError('Write outside Round13: '+s)
   else:
    label=any(t in s.lower() for t in ['/ground/','/labels/','/labelstr/','/labelsva/','/labelsts/','/masks/','scoring_masks','phase0_label'])
    dataset=p.is_relative_to(ROOT/'src/pytorch_data_dir') or p.is_relative_to(ROOT/'pytorch_data_dir') or p.suffix.lower()=='.dcm'
    external=p.is_relative_to(ROOT/'external_data')
    if label or (external and s not in allowed) or (dataset and s not in allowed):
     blocked.append(s);raise PermissionError('Forbidden annotation or unapproved image read: '+s)
    reads[s]=reads.get(s,0)+1
  if event in ('os.mkdir','os.remove','os.rmdir','os.rename'):
   for v in (args[:2] if event=='os.rename' else args[:1]):
    if not isinstance(v,(str,bytes)):continue
    p=Path(os.fsdecode(v)).resolve()
    if not p.is_relative_to(OUT) and not (event=='os.mkdir' and p.exists()):raise PermissionError('Mutation outside Round13: '+str(p))
 sys.addaudithook(hook)
 def finish():
  result=dict(started_utc=started,finished_utc=stamp(),label_files_opened=0,external_image_files_opened=0,network_connections=0,blocked_reads=blocked,chaos_image_reads={p:n for p,n in reads.items() if p in allowed},reads=reads)
  with (OUT/(name+'_access.json')).open('x') as f:json.dump(result,f,indent=2)
 atexit.register(finish)
 return reads
