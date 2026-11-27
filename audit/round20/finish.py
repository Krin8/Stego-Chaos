from common import *
import subprocess
start=time.monotonic()
while not ((A/'SCORING_MANIFEST.json').exists() and (A/'PROBE_MANIFEST.json').exists()):
 gate('wait for scoring and probe seals')
 for name in ['SCORING.log','PROBES.log']:
  if 'Traceback (most recent call last)' in (A/name).read_text():raise RuntimeError('STOP upstream failure '+name)
 if time.monotonic()-start>21600:raise RuntimeError('STOP wait exceeded6h')
 time.sleep(10)
for script in ['score_probes.py','report.py']:
 gate('finalize '+script);cmd=[sys.executable,'-B','-u',str(A/script)]
 with (A/'COMMANDS.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),argv=cmd,script_sha256=sha(A/script)))+'\n')
 with (A/(script+'.log')).open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
 if r.returncode:raise RuntimeError('STOP '+script+' returned '+str(r.returncode))
 print('COMPLETE',script,flush=True)
print('ALL_ANALYSES_COMPLETE',flush=True)
