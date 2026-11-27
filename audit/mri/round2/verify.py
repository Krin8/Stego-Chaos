"""Read-only integrity and arithmetic checks; output restricted to round2."""
import json,hashlib,datetime
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent;B=O.parent
read=lambda p:json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
records=[]
for path,base in [(B/'stageA_manifest.json',B),(O/'stageA_manifest.json',O)]:
 d=read(path);bad=[]
 for field in ['scripts','outputs']:
  for name,h in d[field].items():
   if sha(base/name)!=h:bad.append(name)
 records.append(dict(manifest=str(path),sha256=sha(path),verified_files=sum(len(d[k]) for k in ['scripts','outputs']),mismatches=bad));assert not bad,bad
for seq in ['T1DUAL','T2SPIR']:
 ledger=read(O/seq/'stageA_ledger.json');bad=[p for p in ledger['reads'] if any(s in p for s in ['/Ground/','/labels/','/masks/','phase0_label','/scores.json','/grid_ceilings.json','/crop_retention.json'])];assert not bad,bad
 records.append(dict(sequence=seq,stageA_forbidden_reads=bad,stageA_read_count=len(ledger['reads'])))
seal=read(O/'stageA_manifest.json');assert read(O/'stageB_ledger.json')['timestamp']>seal['timestamp']
scores=read(O/'scores.json');assert len(scores)==600
for r in scores:
 assert len(r['patients'])==20
 for p in r['patients']:
  tp,fp,fn,tn=p['counts'];assert abs(p['iou']-tp/max(tp+fp+fn,1))<1e-12;assert abs(p['dice']-2*tp/max(2*tp+fp+fn,1))<1e-12
 for metric in ['iou','dice']:
  x=np.array([p[metric] for p in r['patients']]);assert abs(x.mean()-r['summary'][metric]['mean'])<1e-12
 if r['abstained']:assert all(p['counts'][0]==0 and p['counts'][1]==0 for p in r['patients'])
for r in read(O/'crop_retention.json'):assert r['full_inside']==r['total']
assert len(read(O/'cluster_precision_recall.json'))==1440
out=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=records,score_rows=len(scores),per_patient_counts_verified=True,empty_abstentions_verified=True,full_frame_retention_verified=True,cluster_diagnostic_rows=1440)
(O/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
