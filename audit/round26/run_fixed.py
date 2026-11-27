"""Continue the amended pipeline only after the in-flight ROI parity process exits cleanly."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
out=Path(__file__).resolve().parent
scratch=Path.home()/'stego_scratch/round26'
start=json.loads((out/'SPACE.jsonl').read_text().splitlines()[0])['epoch']
def status(stage,state):
 t=out/'STATUS.partial';t.write_text(json.dumps(dict(stage=stage,state=state,elapsed_hours=(time.time()-start)/3600,free_GiB=shutil.disk_usage(scratch).free/2**30,epoch=time.time()),indent=2));t.replace(out/'STATUS.json')
def limits():
 if time.time()-start>=86400 or shutil.disk_usage(scratch).free/2**30<15:raise RuntimeError('Time or space stop')
def passed(name):
 p=out/name
 if not p.exists():return False
 rows=json.loads(p.read_text())
 if any(r['unequal_float32_words'] or r.get('mismatched_patches') or not r['sample_match'] or not r['sample_ids_match'] for r in rows):raise RuntimeError('Declared parity failure '+name)
 return len(rows)==5 and all(r['maps_matched']==128 for r in rows)
def run(stage,name,*args):
 status(stage,'running');limits()
 with (out/(stage+'.log')).open('a') as log:
  proc=subprocess.Popen([sys.executable,'-Bu',str(out/name),*args],stdout=log,stderr=subprocess.STDOUT)
  while proc.poll() is None:
   try:limits()
   except RuntimeError:
    proc.terminate();proc.wait();raise
   time.sleep(10)
  if proc.returncode:raise RuntimeError(stage+' failed; see log')
try:
 assert hashlib.sha256((out/'DECLARED.md').read_bytes()).hexdigest()=='51273b1e45f7bb56f60d8105782415bd40f17023f33f6338c5c4b2da8c6a3df2'
 status('ROI parity','running')
 while not passed('PARITY.json'):
  limits()
  # This PID belongs to the already-running original parity process.
  os.kill(1963,0);time.sleep(15)
 if not passed('PARITY_W.json'):run('whole_frame_parity','parity_whole.py')
 assert passed('PARITY_W.json')
 for arm in ('W','R'):run('readout_'+arm,'fixed_readout.py',arm)
 run('shared_K_scoring','fixed_score.py','R')
 run('reporting','fixed_report.py','R');status('report','complete')
except Exception as exc:
 status(str(exc),'stopped');raise
