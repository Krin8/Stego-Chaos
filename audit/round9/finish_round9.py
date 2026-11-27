"""Sequential controller: no labels before verified seal. No methodology changes."""
from pathlib import Path
import subprocess,sys,time,json,datetime,os
P=Path(__file__).resolve().parent;log=P/'stage_a_amended.log'
while True:
 if log.exists() and 'STAGE_A_COMPLETE' in log.read_text() and (P/'amended/stageA_ledger.json').exists():break
 if log.exists() and 'Traceback (most recent call last)' in log.read_text():raise RuntimeError('Stage A failed; scoring remains closed')
 time.sleep(10)
commands=[['seal_amended.py'],['stage_b_amended.py'],['report_amended.py','freeze'],['failure_analysis.py'],['external_eval_v31.py','--images',str(P/'DRY_RUN_IMAGES.json'),'--output',str(P/'external_dry_run'),'--dry-run'],['report_amended.py','report'],['verify_final.py']]
records=[]
for parts in commands:
 name=parts[0].removesuffix('.py')+('_'+parts[1] if len(parts)>1 and not parts[1].startswith('--') else '')
 command=[sys.executable,'-B',str(P/parts[0]),*parts[1:]];start=datetime.datetime.now(datetime.timezone.utc).isoformat();print('START',name,start,flush=True)
 with (P/(name+'.log')).open('x') as stream:
  proc=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2'))
 record=dict(command=command,start=start,finish=datetime.datetime.now(datetime.timezone.utc).isoformat(),returncode=proc.returncode);records.append(record)
 # Each immutable command record is written before verification, apart from verification's own completion record.
 with (P/(name+'_command.json')).open('x') as f:json.dump(record,f,indent=2)
 if proc.returncode:raise RuntimeError('Stopped after failure: '+name+'; see '+str(P/(name+'.log')))
 print('DONE',name,flush=True)
print('ROUND9_COMPLETE',flush=True)
