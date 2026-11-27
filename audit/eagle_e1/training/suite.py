from lib import *
import subprocess,time,datetime,fcntl,traceback
lock=(P/'suite.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
commands=[]
def run(name,*args):
 config_check()
 cmd=[sys.executable,'-B',str(P/name),*map(str,args)]
 commands.append(dict(utc=stamp(),argv=cmd));put(P/'commands.json',commands)
 put(P/'status.json',dict(stage=name,args=args,pid=os.getpid(),start=stamp()))
 subprocess.run(cmd,check=True,cwd=ROOT)
try:
 verified(P/'launch.json')
 for a in arms:
  for seed in (0,1):
   run('train.py',a,seed)
   run('predict.py',a,seed)
   run('score.py',a,seed)
   for step in steps:run('diagnose.py',a,seed,step)
 run('finish.py')
 put(P/'status.json',dict(stage='complete',utc=stamp()))
except BaseException:
 put(P/'status.json',dict(stage='stopped',utc=stamp(),last_command=commands[-1] if commands else None,error=traceback.format_exc()))
 raise
