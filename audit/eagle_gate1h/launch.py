import os,sys,pathlib,datetime,json,hashlib,subprocess,shutil
p=pathlib.Path(__file__).resolve().parent
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
assert not (p/'execution_seal_v2.json').exists(),'Existing retry; inspect before continuing'
(p/'execution_seal_v2.json').write_text(json.dumps(dict(utc=now(),sha256=sha(p/'PROTOCOL.md'),amendment_sha256=sha(p/'TRANSPORT_AMENDMENT.md'),scripts={n:sha(p/n) for n in ['run.py','common.py','launch.py']}),indent=2))
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
def run(stage,split):
 cmd=[sys.executable,'-B',str(p/'run.py'),stage,'--split',split]
 with (p/'commands.txt').open('a') as f:f.write(now()+' '+repr(cmd)+'\n')
 (p/'status.json').write_text(json.dumps(dict(state='running',stage=stage,split=split,utc=now())))
 with (p/f'attempt2_{split}_{stage}.log').open('x') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=p.parents[1])
 if (p/'run_provenance.json').exists():shutil.copyfile(p/'run_provenance.json',p/f'{split}_{stage}_provenance.json')
 (p/'status.json').write_text(json.dumps(dict(stage=stage,split=split,exit_code=r.returncode,utc=now())))
 if r.returncode:raise RuntimeError(f'{split} {stage} failed; inspect log; no restart')
run('predict','train');run('score','train')
d=json.loads((p/'decision.json').read_text())
if d['selected']:
 (p/'FROZEN_WINNER.json').write_text(json.dumps(dict(utc=now(),decision=d,protocol_sha256=sha(p/'PROTOCOL.md')),indent=2))
 run('predict','val');run('score','val')
outcome='PASS: '+d['selected'] if d['selected'] else 'FAIL: no primary-tau cue passed; validation labels remain closed.'
report=(p/'train_REPORT.md').read_text()
report+='\n## Gate decision\n\n'+outcome+'\n'
if d['selected']:report+='\n'+(p/'val_REPORT.md').read_text()+'\nHistorical validation reference:70.83 hard /77.96 F1; compare directly reproduced baseline in the validation table, allowing rounding and aggregation differences.\n'
else:report+='\nNo validation experiment performed. No cue recommended for adoption under this gate.\n'
report+='\n## UNVERIFIED\n\nSpecific non-liver organ identity (binary masks only); generalization beyond this development cohort; seed variability (fixed seed0); validation benefit when gate fails. All choices and soft-field conversion declared before scores.\n'
(p/'REPORT.md').write_text(report)
(p/'status.json').write_text(json.dumps(dict(state='complete',utc=now(),outcome=outcome)))
(p/'final_manifest.json').write_text(json.dumps(dict(utc=now(),files={q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name!='final_manifest.json'},validation_scored=bool(d['selected'])),indent=2))
print(outcome,flush=True)
