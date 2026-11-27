"""Explicitly authorized Drive hydration; no training, scoring or dataset mutation."""
from pathlib import Path
import json,hashlib,datetime,os,sys,subprocess,concurrent.futures,time
P=Path(__file__).resolve().parents[1];ROOT=P.parents[1];OUT=Path(__file__).resolve().parent

def sha(q):
 with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
if len(sys.argv)>1 and sys.argv[1]=='--one':
 q=Path(sys.argv[2]).resolve();dst=Path(sys.argv[3]);assert q.is_relative_to(ROOT) and dst.is_relative_to(OUT)
 # Reading a dataless File Provider file requests its existing cloud bytes.
 data=q.read_bytes();h=hashlib.sha256(data).hexdigest();dst.parent.mkdir(parents=True,exist_ok=True)
 with dst.open('xb') as f:f.write(data)
 print(json.dumps(dict(path=str(q),copy=str(dst),bytes=len(data),sha256=h,online_only=bool(q.stat().st_flags&0x40000000))))
 sys.exit(0)
status=json.loads((P/'resume_status.json').read_text());src=Path(status['availability_record']);src=src if src.is_absolute() else ROOT/src
items=json.loads(src.read_text())['unavailable'];expected={}
for line in (P/'access.jsonl').read_text().splitlines():
 r=json.loads(line)
 if r['event']=='input':expected[r['path']]=r['sha256']
started=stamp();run=OUT/datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ');run.mkdir()
authorization='User explicitly requested "download them" after the 22-file availability stop. This authorizes Google Drive hydration of the listed Gate E2 image and predicted-teacher files only. No training, ground-truth access, method change or score is authorized by this download step. The earlier no-network rule remains for experiment computation. Existing scientific bytes must match their prior access hashes. New independent resident copies are retained here to avoid losing the downloaded bytes to provider eviction.\n'
(run/'AUTHORIZATION.md').write_text(started+'\n\n'+authorization);(run/'AUTHORIZATION.sha256').write_text(sha(run/'AUTHORIZATION.md')+'  AUTHORIZATION.md\n')
(run/'inputs.json').write_text(json.dumps(items,indent=1));results=[]
def one(item):
 q=Path(item['path']).resolve();dst=run/'resident'/q.relative_to(ROOT);cmd=[sys.executable,'-B',str(Path(__file__).resolve()),'--one',str(q),str(dst)]
 try:
  completed=subprocess.run(cmd,capture_output=True,text=True,timeout=120,check=True);d=json.loads(completed.stdout);want=expected.get(str(q));d['expected_sha256']=want;d['verified']=want is not None and d['sha256']==want
  if want is None:d['error']='Prior hash absent; downloaded but provenance UNVERIFIED'
  elif not d['verified']:d['error']='HASH MISMATCH: do not use this input'
  return d
 except subprocess.TimeoutExpired:return dict(path=str(q),error='Drive read timed out after120s; no completed download confirmed')
 except Exception as e:return dict(path=str(q),error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 for d in pool.map(one,items):
  results.append(d);(run/'results.json').write_text(json.dumps(dict(started_utc=started,updated_utc=stamp(),results=results),indent=1));print(json.dumps(d),flush=True)
summary=dict(started_utc=started,finished_utc=stamp(),requested=len(items),verified=sum(r.get('verified',False) for r in results),locally_available=sum(r.get('online_only') is False for r in results),errors=[r for r in results if r.get('error')],bytes=sum(r.get('bytes',0) for r in results),training_started=False,labels_read=0,results=results)
(run/'summary.json').write_text(json.dumps(summary,indent=1));(run/'summary.sha256').write_text(sha(run/'summary.json')+'  summary.json\n');(OUT/'latest.json').write_text(json.dumps(dict(directory=str(run),summary=str(run/'summary.json')),indent=1))
print('SUMMARY',json.dumps({k:v for k,v in summary.items() if k!='results'}),flush=True)
