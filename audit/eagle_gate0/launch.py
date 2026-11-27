"""Seal the declaration, log invocation, and run without external writes/network."""
import pathlib,hashlib,json,datetime,subprocess,sys,os
out=pathlib.Path(__file__).resolve().parent
seal=out/'declaration_seal.json'
if seal.exists():raise RuntimeError('Already launched; inspect existing state before rerun')
seal.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sha256=hashlib.sha256((out/'PROTOCOL.md').read_bytes()).hexdigest()),indent=2))
cmd=[sys.executable,'-B',str(out/'run.py')]
with (out/'commands.txt').open('a') as f:f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+repr(cmd)+'\n')
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
with (out/'run.log').open('x') as log:r=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
(out/'exit.json').write_text(json.dumps(dict(exit_code=r.returncode,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())))
sys.exit(r.returncode)
