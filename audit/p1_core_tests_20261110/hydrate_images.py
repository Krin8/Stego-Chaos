from pathlib import Path
import subprocess,concurrent.futures,json,datetime,stat,hashlib
D=Path(__file__).resolve().parent
p=D/'HYDRATION_AUTHORIZATION.md'
if not p.exists():
 p.write_text('User authorized “make them offline” on 2026-11-10 after the 44-file availability stop. Operational exception to no network: Google Drive materialization of exactly the listed existing CT image inputs only, no new cohort/model download and no label access. Method protocol unchanged.\n')
 (D/'HYDRATION_AUTHORIZATION.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
paths=(D/'ONLINE_ONLY.txt').read_text().splitlines()
def fetch(p):
 assert '/train/images/' in p and p.endswith('.png')
 try:
  subprocess.run(['/bin/cat',p],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True,timeout=45)
  return dict(path=p,local=not bool(Path(p).stat().st_flags&0x40000000),error=None)
 except Exception as e:return dict(path=p,local=not bool(Path(p).stat().st_flags&0x40000000),error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 with (D/'hydration.jsonl').open('a') as f:
  for r in pool.map(fetch,paths):f.write(json.dumps(r)+'\n');f.flush();print(r['local'],r['path'],flush=True)
