"""Sequential gated execution. All grid predictions sealed before label scoring."""
from common import *
import fcntl,traceback
lock=(P/'suite.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
launch=read(P/'launch.json');verify(P/'launch.json',(P/'launch.sha256').read_text().split()[0])
def check():
 for name,h in launch['files'].items():verify(P/name,h)
def run(script,*args):
 check();cmd=[sys.executable,'-B',str(P/script),*map(str,args)]
 with (P/'commands.txt').open('a') as f:f.write(stamp()+' '+subprocess.list2cmdline(cmd)+'\n')
 put(P/'status.json',dict(stage=script,args=args,pid=os.getpid(),utc=stamp()))
 print('RUN',cmd,flush=True);subprocess.run(cmd,cwd=ROOT,check=True)
try:
 assert read(PF/'timing_gate.json')['passed']
 # E0 seed0 already completed and retained as the full readout timing measurement.
 verify(P/'E0_seed0/readout0000/seal.json',(P/'E0_seed0/readout0000/seal.sha256').read_text().split()[0])
 run('readout.py','E0',1,0)
 for seed in [0,1]:
  run('train_run.py',seed)
  run('extract.py',seed)
  for b in [0,300,500]:run('readout.py','E1b',seed,b)
  run('cleanup_temporary.py',seed)
 run('score_report.py')
 put(P/'status.json',dict(stage='complete',utc=stamp(),decision=read(P/'summary.json')['decision']))
except BaseException:
 err=traceback.format_exc();put(P/'status.json',dict(stage='stopped',utc=stamp(),error=err))
 (P/'STOPPED.md').write_text('# Gate E2 stopped\n\nNo automatic restart or parameter change.\n\n```\n'+err+'\n```\n')
 raise
