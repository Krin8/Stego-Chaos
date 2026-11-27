from pathlib import Path
import datetime,fcntl,os,sys,subprocess,traceback,shutil
from PIL import Image
R=Path(__file__).resolve().parent;P=R.parent/'training'
sys.path.insert(0,str(P))
from lib import ROOT,PF,read,put,valid,verified,config_check,steps,sha
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
lock=(P/'suite.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
commands=read(P/'commands.json')
def run(name,*args):
 config_check()
 cmd=[sys.executable,'-B',str(P/name),*map(str,args)]
 commands.append(dict(utc=now(),argv=cmd));put(P/'commands.json',commands)
 put(P/'status.json',dict(stage=name,args=args,pid=os.getpid(),start=now(),continuation=str(R)))
 subprocess.run(cmd,check=True,cwd=ROOT)
try:
 config_check()
 assert read(P/'status.json')['stage']=='stopped'
 lines=subprocess.check_output(['ps','-axo','pid=,comm=,args='],text=True).splitlines()
 hits=[]
 for line in lines:
  row=line.strip().split(None,2)
  if len(row)!=3 or 'python' not in Path(row[1]).name.lower() or int(row[0])==os.getpid():continue
  if any(t in row[2] for t in ['eagle_e1/training/','train_segmentation','/trainer.py','/train_bounded.py','/continue.py']):hits.append(line)
 if hits:raise RuntimeError(hits)
 q=P/'E1b_seed0';assert not (q/'complete.json').exists()
 old=[__import__('json').loads(x) for x in (q/'train.jsonl').read_text().splitlines()];assert old[-1]['batch']==170
 for pt in sorted(q.glob('batch*.pt')):valid(pt,read(pt.with_suffix('.json'))['sha256'])
 for seed in [0,1]:
  f=P/f'E1a_seed{seed}';assert read(f/'complete.json')['optimizer_steps']==500 and (f/'scores.json').is_file()
  d=verified(f/'readout/seal.json')
  for name,h in d['files'].items():valid(f/'readout'/name,h)
  for b in steps:assert (f/f'diagnostic{b:04}/monitor.json').is_file()
 for name in ['E1b_seed1','E1c_seed0','E1c_seed1']:assert not (P/name).exists()
 records=read(ROOT/'audit/naming/image_records.json')
 prior=read(PF/'prediction_inputs.json');count=0
 for rec in records:
  if rec['split']!='train':continue
  f=Path(rec['image']);assert '/train/images/' in str(f)
  valid(f,prior[str(f)])
  with Image.open(f) as im:im.load();assert im.size==(512,512)
  count+=1
 assert count==1869
 put(R/'precheck.json',dict(utc=now(),overlap=hits,train_images_verified_and_decoded=count,validation_label_reads=0,launch=sha(P/'launch.json'),protocol=sha(P.parent/'PROTOCOL.md'),interrupted_completed_steps=170,action='Fresh identical seed-0 run with original sealed trainer. Original 170 updates belong to archived attempt and are not included in the 500-step replacement trajectory. No optimizer state carried forward.'))
 for n in ['status.json','suite.log','commands.json']:shutil.copy2(P/n,R/n)
 q.rename(R/'E1b_seed0_interrupted')
 for arm in ['E1b','E1c']:
  for seed in (0,1):
   run('train.py',arm,seed)
   run('predict.py',arm,seed)
   run('score.py',arm,seed)
   for b in steps:run('diagnose.py',arm,seed,b)
 run('finish.py')
 put(P/'status.json',dict(stage='complete',utc=now(),continuation=str(R)))
except BaseException:
 put(R/'failure.json',dict(utc=now(),error=traceback.format_exc()))
 if (R/'E1b_seed0_interrupted').exists():put(P/'status.json',dict(stage='stopped',utc=now(),last_command=commands[-1],error=traceback.format_exc()))
 raise
