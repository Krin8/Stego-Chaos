"""Launch only image-only components and seal; deliberately contains no Stage B."""
from pathlib import Path
import os,sys,json,hashlib,datetime,subprocess,ast
D=Path(__file__).resolve().parent;R=D.parents[2]
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):
 with p.open('x') as f:json.dump(x,f,indent=2)
def command(s):
 with (D/'commands.txt').open('a') as f:f.write(now()+' | '+s+'\n')
assert sha(D/'DECLARED.md')=='750a2d55801c5d0e389a8bd422c0e3d494380df5f86a470676390c904ad271e6'
assert sha(D/'DECLARED_AMENDMENT.md')=='e454ccb304c519c16d76e34e30d75e604e26b3b514de29d2e148dae678e70a22'
# Install guard in each child BEFORE importing numpy/project modules.
bootstrap="""
from pathlib import Path
import sys,os,json,datetime,atexit
D=Path(sys.argv[1]).resolve();R=D.parents[2];script=sys.argv[2]
sys.dont_write_bytecode=True
reads=[];blocked=[]
def hook(ev,a):
 if ev=='socket.connect':raise PermissionError('Stage A has no network')
 if ev=='open' and not isinstance(a[0],int):
  p=Path(os.fsdecode(a[0])).resolve();s=str(p).lower();mode,flags=a[1:3]
  write=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if write:
   if not p.is_relative_to(D) and str(p)!='/dev/null':raise PermissionError('Stage A write outside isolated directory: '+str(p))
  elif p.is_relative_to(R):
   label=any(x in s for x in ['/ground/','/labels/','/masks/','scoring_masks','phase0_label','results.json','summary.json'])
   if label:blocked.append(str(p));raise PermissionError('Forbidden Stage A label open: '+str(p))
   if p.exists() and p.is_file() and p.stat().st_flags&0x40000000:raise PermissionError('Online-only input: '+str(p))
   reads.append(str(p))
sys.addaudithook(hook)
def save():
 p=D/(script+'.guard.json')
 with p.open('w') as f:json.dump(dict(label_opens=0,blocked_label_attempts=blocked,reads=sorted(set(reads))),f,indent=2)
atexit.register(save)
sys.path.insert(0,str(D));os.chdir(R)
import runpy
runpy.run_path(str(D/script),run_name='__main__')
"""
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
codefiles=['common.py','v31_amended.py','dense_stage_a.py','prototype_stage_a.py','prototype_helpers.py','refinement_helpers.py','run_stage_a_only.py']
for n in codefiles:ast.parse((D/n).read_text())
codehashes={n:sha(D/n) for n in codefiles}
launch=D/'STAGE_A_CODE_SEAL.json'
if launch.exists():assert json.loads(launch.read_text())['files']==codehashes,'Code changed since launch'
else:put(launch,dict(utc=now(),files=codehashes,child_guard=bootstrap,labels_permitted=False,stop_before_stage_b=True))
for script,sealname in [('dense_stage_a.py','DENSE_STAGE_A_SEAL.json'),('prototype_stage_a.py','PROTOTYPE_STAGE_A_SEAL.json')]:
 seal=D/sealname
 if seal.exists():
  for n,h in json.loads(seal.read_text())['files'].items():assert sha(D/n)==h
  print('ALREADY_COMPLETED_VERIFIED',script,flush=True);continue
 command('Stage A guarded subprocess: '+script+'; offline, CPU 2 threads; no scoring')
 print('START',script,now(),flush=True)
 with (D/(script+'.log')).open('a',buffering=1) as log:
  p=subprocess.run([sys.executable,'-u','-c',bootstrap,str(D),script],env=env,stdout=log,stderr=subprocess.STDOUT)
 if p.returncode:
  put(D/('STOP_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json'),dict(utc=now(),script=script,exit=p.returncode,stage_b_run=False))
  raise SystemExit('STOP '+script+' exit '+str(p.returncode))
 g=json.loads((D/(script+'.guard.json')).read_text());assert not g['blocked_label_attempts']
 print('DONE',script,now(),flush=True)
# Confirm every component output; seal the union and the exact executed code.
files=dict(codehashes);ledgers=[];allreads=set()
for script,sealname in [('dense_stage_a.py','DENSE_STAGE_A_SEAL.json'),('prototype_stage_a.py','PROTOTYPE_STAGE_A_SEAL.json')]:
 seal=json.loads((D/sealname).read_text())
 for n,h in seal['files'].items():assert sha(D/n)==h;files[n]=h
 files[sealname]=sha(D/sealname)
 g=json.loads((D/(script+'.guard.json')).read_text());assert not g['blocked_label_attempts'];allreads.update(g['reads']);ledgers.append(script+'.guard.json');files[script+'.guard.json']=sha(D/(script+'.guard.json'))
# Input hashing is guarded by an explicit path deny-list too, and never includes masks.
inputhashes={}
for s in sorted(allreads):
 p=Path(s)
 assert not any(x in s.lower() for x in ['/ground/','/labels/','/masks/','scoring_masks','phase0_label','results.json','summary.json'])
 if p.is_relative_to(D) or not p.is_file():continue
 assert not p.stat().st_flags&0x40000000,p
 inputhashes[s]=sha(p)
put(D/'STAGE_A_INPUT_HASHES.json',inputhashes)
ledger=dict(utc=now(),stage_a_label_opens=0,stage_a_label_hashes=0,stage_a_label_downloads=0,guard_ledgers=ledgers,scoring_masks_status='32 paths recorded by stat only before Stage A; availability may change outside task',user_drive_mask_download='Pending user confirmation at Stage B gate; not performed or inspected by task',stage_b_started=False,external_data_accessed=False)
put(D/'LABEL_USE_LEDGER_STAGE_A.json',ledger)
for n in ['DECLARED.md','DECLARED_AMENDMENT.md','STAGE_A_RESUME_AUTHORIZATION.json','STAGE_A_CODE_SEAL.json','MASKS_PENDING.txt','STAGE_A_INPUT_HASHES.json','LABEL_USE_LEDGER_STAGE_A.json']:files[n]=sha(D/n)
put(D/'STAGE_A_SEAL.json',dict(utc=now(),declaration_sha256=sha(D/'DECLARED.md'),amendment_sha256=sha(D/'DECLARED_AMENDMENT.md'),files=files,raw_label_opens=0,stage_b_started=False))
h=sha(D/'STAGE_A_SEAL.json');(D/'STAGE_A_SEAL.sha256').write_text(h+'  STAGE_A_SEAL.json\n')
(D/'STAGE_A_COMPLETE.md').write_text('# Stage A sealed; stopped before Stage B\n\nZero scoring-mask opens, hashes or downloads. Per-fold K8/N3 teacher refits retained.\n\nSeal SHA256: '+h+'\n\nAwait user to make masks available offline through Drive. At the Stage B gate, stat every required mask, then verify earlier expected hashes where available before scoring. No Stage B process has been launched.\n')
command('All Stage A outputs and inputs sealed; STOP before Stage B')
print('STAGE_A_COMPLETE_STOP_BEFORE_B',h,now(),flush=True)
