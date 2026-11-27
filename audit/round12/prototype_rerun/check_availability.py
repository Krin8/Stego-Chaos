"""Metadata-only availability gate. Never opens pixels, feature arrays or labels."""
from pathlib import Path
import json,hashlib,datetime,collections
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[2]
def state(p):
 try:
  s=p.stat()
 except FileNotFoundError:return 'missing'
 return 'online-only' if getattr(s,'st_flags',0)&0x40000000 else 'resident'
def read(p):
 assert state(p)=='resident',str(p)
 return json.loads(p.read_text())
assert hashlib.sha256((OUT/'DECLARED_AMENDMENT.md').read_bytes()).hexdigest()==(OUT/'DECLARED_AMENDMENT.sha256').read_text().split()[0]
a=read(ROOT/'audit/round12/predictions/access.json')
paths=set(a['expected_inputs'])|set(a['images'])
# The parent Stage-A registry covers actual prior inference dependencies. Include
# geometry, original CT pixels used for naming, and every resident source read.
for r in a['reads']:
 if not r.get('label',False):paths.add(r['path'])
for rel in ['audit/naming/body_patch_geometry.npy','audit/naming/patch_centres_xy.npy','audit/naming/image_records.json','audit/round7/text_embeddings.npy','audit/round7/stage_a.py','audit/eagle_e1/preflight/panel.py','audit/eagle_e1/training/predict.py','audit/eagle_r2b/inherited.py','audit/round9/AMENDED_FOLDS.json','audit/improve/B2_448_features.npy','audit/round5/phaseB/V12_features.npy']:
 paths.add(str(ROOT/rel))
for r in read(ROOT/'audit/naming/image_records.json'):paths.add(r['image'])
rows=[]
for s in sorted(paths):
 p=Path(s)
 # Only input files, not directories or interpreter pseudopaths.
 if not p.is_absolute():continue
 if p.is_dir():continue
 st=state(p)
 rows.append(dict(path=str(p),status=st,size=p.stat().st_size if st!='missing' else None))
result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),metadata_only=True,label_opens=0,download_attempts=0,passed=all(x['status']=='resident' for x in rows),counts=dict(collections.Counter(x['status'] for x in rows)),rows=rows,remaining=[x for x in rows if x['status']!='resident'])
p=OUT/'INPUT_AVAILABILITY.json'
with p.open('x') as f:json.dump(result,f,indent=2)
(OUT/'INPUT_AVAILABILITY.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  INPUT_AVAILABILITY.json\n')
with (OUT/'commands.txt').open('a') as f:f.write(result['utc']+' | python3 audit/round12/prototype_rerun/check_availability.py (metadata-only; zero labels/pixels/features opened)\n')
print(json.dumps({k:result[k] for k in ['passed','counts','label_opens','download_attempts']}))
for r in result['remaining']:print(r['status'],r['path'])
