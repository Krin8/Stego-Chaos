from pathlib import Path
import json,hashlib,datetime,sys,subprocess,concurrent.futures
P=Path(__file__).resolve().parents[1];O=P/'resume';R=Path(json.loads((P/'DECLARATION.json').read_text())['root'])
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(n,v):(O/n).write_text(json.dumps(v,indent=2)+'\n')
paths=[Path(x).resolve() for x in (P/'ONLINE_ONLY.txt').read_text().splitlines() if x];assert len(paths)==87 and all(q.suffix=='.png' and '/train/images/' in str(q) for q in paths)
if len(sys.argv)>1:
 q=Path(sys.argv[1]);assert q in paths
 b=q.read_bytes();dst=O/'downloads'/q.name
 with dst.open('xb') as f:f.write(b)
 print(json.dumps(dict(path=str(q),copy=str(dst),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),online_only=bool(q.stat().st_flags&0x40000000))));sys.exit()
assert sha(P/'PROTOCOL.md')==json.loads((P/'DECLARATION.json').read_text())['protocol_sha256']
put('DOWNLOAD_AUTHORIZATION.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),authorization='User: make those 87 online-only CT images offline and continue',scope=[str(q) for q in paths],labels=0,protocol_sha256=sha(P/'PROTOCOL.md')))
expected={}
for line in (R/'audit/eagle_e2/access.jsonl').read_text().splitlines():
 v=json.loads(line)
 if v.get('event')=='input':expected[str(Path(v['path']).resolve())]=v['sha256']
results=[]
def one(q):
 try:
  c=subprocess.run([sys.executable,'-B',__file__,str(q)],capture_output=True,text=True,timeout=120,check=True);v=json.loads(c.stdout);v['expected']=expected.get(str(q));v['verified']=v['sha256']==v['expected'];return v
 except Exception as e:return dict(path=str(q),error=str(e))
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 for v in pool.map(one,paths):
  results.append(v);put('download_progress.json',results);print(len(results),v['path'],v.get('verified'),v.get('error',''),flush=True)
put('download_summary.json',dict(results=results,requested=len(paths),verified=sum(v.get('verified',False) for v in results),labels_opened=0))
assert all(v.get('verified') for v in results),'Unverified input; stop'
