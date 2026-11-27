"""User-authorized exact image hydration; no decoding, labels, scoring or inference."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,subprocess,sys,time,shutil,datetime,hashlib
OUT=Path(__file__).resolve().parent;LIST=OUT.parent/'ONLINE_ONLY_REQUIRED_PARITY.txt'
paths=[Path(x) for x in LIST.read_text().splitlines()];assert len(paths)==339 and len(set(paths))==339
for p in paths:
 assert ('/DICOM_anon/' in str(p) and p.suffix=='.dcm') or ('/preprocessed_v2/val/images/' in str(p) and p.suffix=='.png'),p
 assert '/Ground/' not in str(p) and '/labels/' not in str(p)
start=time.monotonic();results=[]
def stat_record(p):
 s=p.stat();return {'flags':s.st_flags,'online_only':bool(s.st_flags&0x40000000),'bytes':s.st_size,'allocated_bytes':s.st_blocks*512}
def download(p):
 before=stat_record(p);rec={'path':str(p),'before':before,'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};t=time.monotonic()
 if not before['online_only']:rec['action']='already_local; no contents read'
 elif shutil.disk_usage(Path.home()).free/2**30<15:rec['error']='STOP disk below15GiB'
 else:
  # Sequential binary reads request materialization from the filesystem provider.
  # Bytes are discarded; no image decoder, model, label file or analysis is used.
  code='import sys\np=sys.argv[1]\nn=0\nwith open(p,"rb") as f:\n while True:\n  b=f.read(1048576)\n  if not b:break\n  n+=len(b)\nprint(n)\n'
  try:
   c=subprocess.run([sys.executable,'-c',code,str(p)],capture_output=True,text=True,timeout=90)
   rec['action']='filesystem-triggered Google Drive hydration; image bytes discarded without decoding'
   rec['returncode']=c.returncode
   if c.returncode:rec['error']=c.stderr[-2000:]
   else:rec['bytes_streamed']=int(c.stdout.strip())
  except subprocess.TimeoutExpired:rec['error']='90-second file-provider read timeout; child process terminated'
 rec['after']=stat_record(p);rec['seconds']=time.monotonic()-t;return rec
with ThreadPoolExecutor(max_workers=4) as pool:
 futures=[pool.submit(download,p) for p in paths]
 for future in as_completed(futures):
  r=future.result();results.append(r)
  with (OUT/'download_events.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
  print(json.dumps({'completed':len(results),'total':len(paths),'local_in_completed':sum(not x['after']['online_only'] for x in results),'errors':sum('error' in x for x in results),'elapsed_seconds':round(time.monotonic()-start,1),'latest':r['path'],'error':r.get('error')}),flush=True)
final=[{'path':str(p),**stat_record(p)} for p in paths];pending=[x['path'] for x in final if x['online_only']]
report={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'authorization':'user requested make those required files available offline','method':'first18 requested pinned with Google Drive Finder Make available offline; remaining binary streaming triggers file-provider hydration','persistent_pin_status':'Finder-requested first18; not verified or asserted for remaining files','source_list_sha256':hashlib.sha256(LIST.read_bytes()).hexdigest(),'total':len(paths),'local':len(paths)-len(pending),'online_only':len(pending),'final_stat_records':final,'errors':[x for x in results if 'error' in x],'label_opens':0,'image_bytes_decoded':0,'no_scoring_or_inference':True,'elapsed_seconds':time.monotonic()-start,'free_GiB':shutil.disk_usage(Path.home()).free/2**30}
(OUT/'STATUS.json').write_text(json.dumps(report,indent=2)+'\n');(OUT/'STILL_ONLINE_ONLY.txt').write_text('\n'.join(pending)+('\n' if pending else ''));print('FINAL',json.dumps({k:v for k,v in report.items() if k not in ['errors','final_stat_records']}),flush=True)
