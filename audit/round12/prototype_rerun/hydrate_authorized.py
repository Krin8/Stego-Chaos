"""Read/hash only the 16 explicitly authorized inputs; no label reads."""
from pathlib import Path
import json,hashlib,datetime,subprocess,sys,time,shutil,concurrent.futures
D=Path(__file__).resolve().parent
R=D.parents[2]
want='e454ccb304c519c16d76e34e30d75e604e26b3b514de29d2e148dae678e70a22'
assert hashlib.sha256((D/'DECLARED_AMENDMENT.md').read_bytes()).hexdigest()==want
if len(sys.argv)==3 and sys.argv[1]=='--one':
 p=Path(sys.argv[2]); allowed={str(Path(s).resolve()) for s in (D/'ONLINE_ONLY.txt').read_text().splitlines()}
 assert str(p.resolve()) in allowed
 h=hashlib.sha256();n=0
 with p.open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b);n+=len(b)
 print(json.dumps(dict(path=str(p),bytes=n,sha256=h.hexdigest(),resident=not bool(p.stat().st_flags&0x40000000))))
 sys.exit()
paths=[Path(s) for s in (D/'ONLINE_ONLY.txt').read_text().splitlines()]
needed=sum(p.stat().st_size for p in paths if p.stat().st_flags&0x40000000)
assert shutil.disk_usage(D).free>needed+3*1024**3
stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'); log=D/('hydration_'+stamp+'.jsonl')
expected=json.loads((R/'audit/round12/predictions/access.json').read_text()); hashes={str(Path(k).resolve()):v for group in ['expected_inputs','images'] for k,v in expected[group].items()}
with (D/'commands.txt').open('a') as f:f.write(stamp+' | python3 audit/round12/prototype_rerun/hydrate_authorized.py; scoped byte-read/hash hydration of ONLINE_ONLY.txt; 900-second timeout/file; no data writes or labels\n')
def work(p):
 t=time.monotonic()
 try:
  q=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--one',str(p)],capture_output=True,text=True,timeout=900)
  if q.returncode: return dict(path=str(p),ok=False,error=q.stderr[-1500:],seconds=time.monotonic()-t)
  v=json.loads(q.stdout);v['expected_sha256']=hashes.get(str(p.resolve()));v['hash_matches']=v['expected_sha256']==v['sha256'];v['ok']=v['resident'] and v['hash_matches'] and v['bytes']==p.stat().st_size;v['seconds']=time.monotonic()-t;return v
 except subprocess.TimeoutExpired:return dict(path=str(p),ok=False,error='Byte read timed out after 900 seconds',seconds=time.monotonic()-t)
print(json.dumps(dict(files=len(paths),pending_bytes=needed,receipt=str(log))),flush=True)
with log.open('x',buffering=1) as f,concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 for v in pool.map(work,sorted(paths,key=lambda p:p.stat().st_size)):
  f.write(json.dumps(v)+'\n');print(json.dumps(v),flush=True)
print('Hydration attempts complete',flush=True)
