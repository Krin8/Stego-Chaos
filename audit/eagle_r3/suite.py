from pathlib import Path
import sys,subprocess,time,json,hashlib
p=Path(__file__).resolve().parent
def status(stage,error=None):(p/'status.json').write_text(json.dumps(dict(stage=stage,error=error,time=time.time())))
try:
 for stage in ['predict','score','report']:
    status(stage);subprocess.run([sys.executable,'-B',str(p/(stage+'.py'))],check=True)
    if stage=='predict':
        digest=hashlib.sha256((p/'prediction_seal.json').read_bytes()).hexdigest()
        (p/'prediction_seal.sha256').write_text(digest+'  prediction_seal.json\n')
 status('complete')
except Exception as e:status('stopped',repr(e));raise

