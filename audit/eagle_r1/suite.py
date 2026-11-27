from pathlib import Path
import json,subprocess,sys,os,hashlib,time
p=Path(__file__).resolve().parent
def sha(q):return hashlib.file_digest(q.open('rb'),'sha256').hexdigest()
def run(script,split):
    (p/'status.json').write_text(json.dumps(dict(stage=script,split=split,started=time.time())))
    subprocess.run([sys.executable,'-B',str(p/script),split],check=True)
try:
    run('predict.py','train');run('score.py','train')
    r=(p/'train_report.md').read_text()
    if json.loads((p/'freeze.json').read_text())['passes']:
        run('predict.py','val');run('score.py','val');r+='\n'+(p/'val_report.md').read_text()+'\nInductive reference F1 = 77.96%.\n'
    else:r+='\nValidation label reads: zero.\n'
    manifest={q.name:sha(q) for q in sorted(p.iterdir()) if q.is_file() and q.suffix in ['.md','.py','.json','.jsonl','.sha256'] and q.name not in ['status.json','REPORT.md','manifest.json']}
    (p/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (p/'REPORT.md').write_text(r+'\nEvidence manifest SHA-256: '+sha(p/'manifest.json')+'\n')
    (p/'status.json').write_text(json.dumps(dict(stage='complete')))
except Exception as e:
    (p/'status.json').write_text(json.dumps(dict(stage='failed',error=str(e))));raise
