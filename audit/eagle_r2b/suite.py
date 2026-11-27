from pathlib import Path
import json,sys,subprocess,os,time
p=Path(__file__).resolve().parent
def status(**kw):(p/'status.json').write_text(json.dumps(dict(timestamp=time.time(),**kw)))
def run(script,*args):
    status(stage=script,args=args)
    subprocess.run([sys.executable,'-B',str(p/script),*args],check=True)
try:
    run('report.py')
    run('predict.py','train');run('score.py','train')
    if json.loads((p/'freeze.json').read_text())['passes']:
        run('predict.py','val');run('score.py','val')
    run('report.py');status(stage='complete')
except Exception as ex:
    status(stage='stopped',error=str(ex));raise
