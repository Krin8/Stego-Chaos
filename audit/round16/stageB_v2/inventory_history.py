"""Filename/stat-only inventory of historical access records; no label content."""
from pathlib import Path
import os,re,json,hashlib,shutil,datetime
R=Path.cwd();A=R/'audit/round16/stageB_v2';S=Path.home()/'stego_scratch';pattern=re.compile(r'ledger|(?:^|[_ .-])logs?(?:$|[_ .-])|reads|opened|events|commands|manifest|stdout|stderr|history',re.I)
roots=[R/'audit',R/'logs',R/'experiments',S];rows=[];seen=set()
for root in roots:
 if not root.exists():continue
 for base,dirs,files in os.walk(root,followlinks=False):
  p=Path(base);dirs[:]=[d for d in dirs if d not in ['__pycache__','.git','.cache','cache','mpl','weights','features','features_third']]
  if p.is_relative_to(A) or p.is_relative_to(S/'round16/stageB_v2'):dirs[:]=[];continue
  for name in files:
   q=p/name
   if q.suffix.lower() not in ['.json','.jsonl','.log','.txt','.md','.out','.err'] or not(pattern.search(name) or q.suffix.lower() in ['.log','.out','.err']):continue
   real=str(q.resolve())
   if real in seen:continue
   seen.add(real)
   try:st=q.stat();rows.append({'path':real,'size':st.st_size,'flags':getattr(st,'st_flags',0),'online_only':bool(getattr(st,'st_flags',0)&0x40000000)})
   except OSError as e:rows.append({'path':real,'error':str(e)})
if shutil.disk_usage(S/'round16/stageB_v2').free/2**30<15:raise RuntimeError('STOP disk')
x={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'method':'filename enumeration and stat only; no candidate content read','roots':list(map(str,roots)),'candidate_files':len(rows),'unavailable':[r for r in rows if r.get('online_only') or r.get('error')],'rows':rows,'labels_opened':0};p=A/'HISTORICAL_RECORD_INVENTORY.json';p.write_text(json.dumps(x,indent=2)+'\n');(A/'HISTORICAL_RECORDS_ONLINE_ONLY.txt').write_text(''.join(r['path']+'\n' for r in x['unavailable']));print(json.dumps({'candidates':len(rows),'unavailable':len(x['unavailable']),'bytes':sum(r.get('size',0) for r in rows),'unavailable_paths':[r['path'] for r in x['unavailable'][:30]]},indent=2))
