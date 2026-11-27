"""Continue after provider eviction; frozen numerical scripts remain unchanged."""
from common import *
import fcntl,traceback,shutil
lock=(P/'suite.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
launch=read(P/'launch.json');verify(P/'launch.json',(P/'launch.sha256').read_text().split()[0])
def check():
 for name,h in launch['files'].items():verify(P/name,h)
def verified_readout(folder):
 q=folder/'seal.json';verify(q,q.with_suffix('.sha256').read_text().split()[0])
 for f,h in read(q)['files'].items():verify(folder/f,h)
def run(script,*args):
 check();cmd=[sys.executable,'-B',str(P/script),*map(str,args)]
 with (P/'commands.txt').open('a') as f:f.write(stamp()+' '+subprocess.list2cmdline(cmd)+'\n')
 put(P/'status.json',dict(stage=script,args=args,pid=os.getpid(),utc=stamp(),recovery=True))
 print('RUN',cmd,flush=True);subprocess.run(cmd,cwd=ROOT,check=True)
try:
 check();overlap();assert read(PF/'timing_gate.json')['passed']
 assert not (P/'fit_label_reads.jsonl').exists() and not (P/'heldout_label_reads.jsonl').exists()
 for seed in [0,1]:verified_readout(P/f'E0_seed{seed}/readout0000')
 f=P/'E1b_seed0';assert read(f/'complete.json')['optimizer_steps']==500
 for b in [0,300,500]:
  q=f/f'batch{b:04}.pt';verify(q,read(q.with_suffix('.json'))['sha256'])
 for b in [300,500]:
  q=f/f'codes{b:04}.npy';verify(q,read(q.with_suffix('.json'))['sha256'])
 archive=P/'recovery_20261104';archive.mkdir(exist_ok=False)
 for name in ['status.json','REPORT.md','STOPPED.md','resume_status.json']:
  if (P/name).exists():shutil.copyfile(P/name,archive/name)
 failed=f/'readout0000';assert not (failed/'seal.json').exists()
 preserved={q.name:sha(q) for q in failed.iterdir() if q.is_file()}
 failed.rename(archive/'unsealed_readout0000')
 put(archive/'receipt.json',dict(utc=stamp(),reason='readout interrupted by cloud eviction; retain unsealed partial outputs, rerun same frozen readout; no retraining',files=preserved,protocol=sha(P/'PROTOCOL.md'),runner_sha256=sha(Path(__file__))))
 run('readout.py','E1b',0,0)
 for name,h in preserved.items():verify(f/'readout0000'/name,h)
 for b in [300,500]:run('readout.py','E1b',0,b)
 run('cleanup_temporary.py',0)
 assert not (P/'E1b_seed1').exists(),'Do not overwrite or resume an interrupted training run'
 run('train_run.py',1)
 run('extract.py',1)
 for b in [0,300,500]:run('readout.py','E1b',1,b)
 run('cleanup_temporary.py',1)
 run('score_report.py')
 put(P/'status.json',dict(stage='complete',utc=stamp(),decision=read(P/'summary.json')['decision'],recovery=True))
except BaseException:
 err=traceback.format_exc();put(P/'status.json',dict(stage='stopped',utc=stamp(),error=err,recovery=True));(P/'RECOVERY_STOPPED.md').write_text('# Recovery stopped\n\n```\n'+err+'\n```\n');raise
