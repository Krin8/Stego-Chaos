"""Materialize exactly the219 CHAOS image paths explicitly authorized by user."""
from pathlib import Path
import json,hashlib,datetime,concurrent.futures
OUT=Path(__file__).resolve().parent
paths=json.loads((OUT/'CHAOS_INPUT_AVAILABILITY.json').read_text())['unavailable']
assert len(paths)==219 and all('/CT/' in p and p.endswith('.dcm') and '/DICOM_anon/' in p for p in paths)
receipt={'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'user_authorization':'Make those CHAOS inputs available offline','paths':paths,'labels':False}
(OUT/'HYDRATION_AUTHORIZATION.json').write_text(json.dumps(receipt,indent=2)+'\n')
def materialize(name):
 p=Path(name);before=p.stat().st_flags;h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return {'path':name,'flags_before':before,'flags_after':p.stat().st_flags,'sha256':h.hexdigest(),'bytes':p.stat().st_size,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,(OUT/'hydration_receipts.jsonl').open('a',buffering=1) as log:
 for i,r in enumerate(pool.map(materialize,paths)):
  log.write(json.dumps(r)+'\n')
  if (i+1)%10==0:print('HYDRATED',i+1,'/',len(paths),flush=True)
remaining=[p for p in paths if Path(p).stat().st_flags&0x40000000]
(OUT/'HYDRATION_RESULT.json').write_text(json.dumps({'requested':len(paths),'remaining_online':remaining,'label_opens':0,'external_cohort_opens':0},indent=2)+'\n')
print('DONE',len(paths),'remaining',len(remaining),flush=True)
