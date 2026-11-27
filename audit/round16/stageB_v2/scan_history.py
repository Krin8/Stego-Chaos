"""Historical metadata-only audit scan. Labels and online-only contents are never read."""
from pathlib import Path
import json,re,hashlib,shutil,datetime
R=Path.cwd();A=R/'audit/round16/stageB_v2';S=Path.home()/'stego_scratch/round16/stageB_v2';inv=json.loads((A/'HISTORICAL_RECORD_INVENTORY.json').read_text())['rows']+json.loads((A/'HISTORICAL_RECORD_INVENTORY_SUPPLEMENT.json').read_text())['rows'];files=[];hits=[];skipped=[]
for row in inv:
 p=Path(row['path'])
 try:st=p.stat()
 except OSError as e:skipped.append({'path':str(p),'reason':str(e)});continue
 if st.st_flags&0x40000000:skipped.append({'path':str(p),'reason':'online-only'});continue
 if shutil.disk_usage(S).free/2**30<15:raise RuntimeError('STOP disk')
 assert p.suffix.lower() in ['.json','.jsonl','.log','.txt','.md','.out','.err']
 b=p.read_bytes();text=b.decode('utf-8',errors='replace');ids=sorted(set(re.findall(r'amos_\d{4}',text,re.I)));files.append({'path':str(p),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'amos_ids':ids})
 if ids:
  contexts=[]
  for i,line in enumerate(text.splitlines(),1):
   if re.search(r'amos_\d{4}',line,re.I) and re.search(r'label|open|decode|read',line,re.I):contexts.append({'line':i,'text':line[:700]})
  hits.append({'path':str(p),'amos_ids':ids,'contexts':contexts[:100]})
x={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':files,'hits':hits,'skipped':skipped,'label_arrays_opened':0,'online_content_reads':0,'producer':__file__};(A/'HISTORICAL_LOCAL_SCAN.json').write_text(json.dumps(x,indent=2)+'\n');print('local files',len(files),'AMOS hits',len(hits),'skipped',len(skipped),flush=True)
for h in hits:
 if any('labelsTr/' in c['text'] or 'labelsVa/' in c['text'] for c in h['contexts']):print(h['path'],len(h['amos_ids']),flush=True)
