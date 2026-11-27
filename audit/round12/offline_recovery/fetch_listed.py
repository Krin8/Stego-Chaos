"""Materialize only the previously listed Drive files and hash their actual bytes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import hashlib, json, os, shutil, time

here=Path(__file__).resolve().parent
root=here.parents[2]
lists=here.parent/'availability_20261102T184108Z'
paths={}
for group in ['required_inputs_remaining','historical_hash_inputs_remaining']:
    for row in (lists/(group+'.txt')).read_text().splitlines():
        if not row or row.startswith('#'): continue
        path=Path(row.split('\t')[-1]).resolve(strict=True)
        assert path.is_relative_to(root) and path.is_file()
        paths[path]=group
stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
pending=sum(p.stat().st_size for p in paths if p.stat().st_flags & 0x40000000)
assert shutil.disk_usage(here).free > pending+3*1024**3
def get(p):
    started=time.monotonic()
    try:
        size=p.stat().st_size
        h=hashlib.sha256()
        n=0
        with p.open('rb') as f:
            while chunk:=f.read(2**20):
                h.update(chunk); n+=len(chunk)
        resident=not bool(p.stat().st_flags & 0x40000000)
        return dict(path=str(p),group=paths[p],bytes=n,sha256=h.hexdigest(),resident=resident,ok=n==size and resident,seconds=round(time.monotonic()-started,2))
    except OSError as e:return dict(path=str(p),group=paths[p],error=str(e),ok=False)
with (here/(stamp+'.jsonl')).open('x',buffering=1) as log, ThreadPoolExecutor(max_workers=5) as pool:
    ordered=sorted(paths,key=lambda p:(paths[p]!='required_inputs_remaining',p.stat().st_size))
    jobs=[pool.submit(get,p) for p in ordered]
    for job in as_completed(jobs):log.write(json.dumps(job.result())+'\n')
