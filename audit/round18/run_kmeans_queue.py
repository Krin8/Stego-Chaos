"""Sequential, resumable image-only queue. Never launches Stage B."""
import datetime,hashlib,json,subprocess,sys,shutil
from pathlib import Path
A=Path(__file__).resolve().parent;S=Path.home()/'stego_scratch/round18';R=A.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources={str(p):sha(p) for p in [A/'kmeans_stage_a.py',A/'runtime.py',A/'DECLARED.md',A/'DECLARED_CORRECTION_1.md',A/'IMPLEMENTATION_DETAILS.md']}
receipt=S/'KMEANS_QUEUE.json'
record={'started':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sources':sources,'phases':[],'labels_opened':0}
receipt.write_text(json.dumps(record,indent=2)+'\n')
for phase in ['fit','name','scores']:
    assert all(sha(Path(p))==h for p,h in sources.items())
    assert shutil.disk_usage(S).free>=15*2**30
    cmd=[sys.executable,'-B',str(A/'kmeans_stage_a.py'),phase]
    log=S/('kmeans_'+phase+'.log')
    with (A/'COMMANDS.jsonl').open('a') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'argv':cmd,'log':str(log)})+'\n')
    with log.open('a') as f:result=subprocess.run(cmd,cwd=R,stdout=f,stderr=subprocess.STDOUT)
    record['phases'].append({'phase':phase,'returncode':result.returncode,'finished':datetime.datetime.now(datetime.timezone.utc).isoformat(),'log':str(log)})
    receipt.write_text(json.dumps(record,indent=2)+'\n')
    if result.returncode:raise SystemExit(result.returncode)
print('KMEANS_QUEUE_COMPLETE_NO_LABELS',flush=True)
