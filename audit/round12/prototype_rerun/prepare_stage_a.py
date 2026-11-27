"""Record Stage-A-only authorization; inspect scoring masks by stat ONLY."""
from pathlib import Path
import json,hashlib,datetime,shutil
D=Path(__file__).resolve().parent;R=D.parents[2]
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(R/'audit/round12/DECLARED.md')=='750a2d55801c5d0e389a8bd422c0e3d494380df5f86a470676390c904ad271e6'
assert sha(D/'DECLARED_AMENDMENT.md')=='e454ccb304c519c16d76e34e30d75e604e26b3b514de29d2e148dae678e70a22'
# Prior receipt contains paths/status, not mask contents. Never open masks here.
a=json.loads(sorted(D.glob('ALL_INPUT_AVAILABILITY_*.json'))[-1].read_text());missing=[];pending=[]
for r in a['rows']:
 p=Path(r['path']);islabel=('/labels/' in str(p).lower() or '/ground/' in str(p).lower() or 'scoring_masks' in str(p).lower())
 try:online=bool(p.stat().st_flags&0x40000000)
 except FileNotFoundError:
  missing.append(str(p));continue
 if online:
  if islabel:pending.append(str(p))
  else:missing.append(str(p))
with (D/'MASKS_PENDING.txt').open('x') as f:f.write('\n'.join(sorted(pending))+'\n')
assert not missing,missing
shutil.copyfile(R/'audit/round12/DECLARED.md',D/'DECLARED.md')
(D/'DECLARED.sha256').write_text(sha(D/'DECLARED.md')+'  DECLARED.md\n')
record=dict(utc=now,authority='User latest instruction: proceed with Stage A only; pending masks do not block Stage A; stop after prediction seal before Stage B.',declaration_sha256=sha(D/'DECLARED.md'),amendment_sha256=sha(D/'DECLARED_AMENDMENT.md'),per_fold_teacher_refit=True,stage_a_nonlabel_inputs_resident=True,pending_mask_count=len(pending),mask_access='Filesystem stat only; no contents read, hashed or downloaded',stage_a_label_opens=0,user_mask_download='Pending: user will perform via Drive app outside task after Stage A seal; not yet confirmed',stage_b_authorized=False)
with (D/'STAGE_A_RESUME_AUTHORIZATION.json').open('x') as f:json.dump(record,f,indent=2)
(D/'STAGE_A_RESUME_AUTHORIZATION.sha256').write_text(sha(D/'STAGE_A_RESUME_AUTHORIZATION.json')+'  STAGE_A_RESUME_AUTHORIZATION.json\n')
with (D/'commands.txt').open('a') as f:f.write(now+' | python3 audit/round12/prototype_rerun/prepare_stage_a.py; mask paths stat only, original declarations unchanged, Stage A-only authorization recorded\n')
print(json.dumps(record))
