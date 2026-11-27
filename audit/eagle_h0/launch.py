import pathlib,hashlib,json,datetime,subprocess,os,sys
p=pathlib.Path(__file__).resolve().parent
def sha(q):
 h=hashlib.sha256()
 with q.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
assert not (p/'declaration_seal.json').exists()
(p/'declaration_seal.json').write_text(json.dumps(dict(utc=now(),protocol_sha256=sha(p/'PROTOCOL.md'),script_sha256={n:sha(p/n) for n in ['run.py','common.py','report.py','launch.py']}),indent=2))
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
for script in ['run.py','report.py']:
 cmd=[sys.executable,'-B',str(p/script)]
 with (p/'commands.txt').open('a') as f:f.write(now()+' '+repr(cmd)+'\n')
 (p/'status.json').write_text(json.dumps(dict(state='running',script=script,utc=now())))
 with (p/(script+'.log')).open('x') as log:r=subprocess.run(cmd,env=env,cwd=p.parents[1],stdout=log,stderr=subprocess.STDOUT)
 if r.returncode:
  (p/'status.json').write_text(json.dumps(dict(state='failed',script=script,exit=r.returncode,utc=now())))
  raise RuntimeError('Study stopped; inspect '+script+'.log')
(p/'status.json').write_text(json.dumps(dict(state='complete',utc=now())))
(p/'final_manifest.json').write_text(json.dumps(dict(utc=now(),files={q.name:sha(q) for q in p.iterdir() if q.is_file() and q.name!='final_manifest.json'}),indent=2))
print('Gate H0 complete',flush=True)
