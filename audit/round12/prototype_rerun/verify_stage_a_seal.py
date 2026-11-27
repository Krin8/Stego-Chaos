"""Verify only generated predictions, source hashes and image-only metadata."""
from pathlib import Path
import json,hashlib,datetime,sys,os
D=Path(__file__).resolve().parent;R=D.parents[2]
def deny(ev,a):
 if ev=='open' and not isinstance(a[0],int):
  p=str(Path(os.fsdecode(a[0])).resolve()).lower()
  if any(s in p for s in ['/ground/','/labels/','/masks/','scoring_masks','phase0_label']):raise PermissionError('Scoring masks remain closed: '+p)
 if ev=='socket.connect':raise PermissionError('No network')
sys.addaudithook(deny)
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
seal=D/'STAGE_A_SEAL.json';m=read(seal)
assert sha(seal)==(D/'STAGE_A_SEAL.sha256').read_text().split()[0]
for rel,h in m['files'].items():assert sha(D/rel)==h,rel
assert m['raw_label_opens']==0 and m['stage_b_started'] is False
assert m['declaration_sha256']==sha(D/'DECLARED.md')==sha(R/'audit/round12/DECLARED.md')=='750a2d55801c5d0e389a8bd422c0e3d494380df5f86a470676390c904ad271e6'
assert m['amendment_sha256']==sha(D/'DECLARED_AMENDMENT.md')=='e454ccb304c519c16d76e34e30d75e604e26b3b514de29d2e148dae678e70a22'
for n,h in read(D/'STAGE_A_CODE_SEAL.json')['files'].items():assert sha(D/n)==h,n
checks={};groups=read(D/'predictions/groups.json')
for s,expected in [('CT',2341),('T1DUAL',500),('T2SPIR',492)]:
 files=sorted((D/'predictions'/s).glob('*.npz'));assert len(files)==expected
 assert [p.stem for p in files]==[f'{i:04d}' for i in range(expected)]
 checks[s]=dict(slices=expected,cells=len(groups[s]['cells']))
p=read(D/'prototype_predictions/groups.json');assert len(p)==10
folds=read(R/'audit/round9/AMENDED_FOLDS.json')['CT'];records=read(R/'audit/naming/image_records.json')
proto=[]
for key,v in p.items():
 d=D/'prototype_predictions'/key;f=folds[v['fold']-1]
 assert set(v['fit_patients'])==set(f['train']) and set(v['test_patients'])==set(f['test']) and not set(f['train'])&set(f['test'])
 fit=set(v['fit_indices']);test=set(v['test_indices']);assert not fit&test and fit|test==set(range(2341))
 assert {str(records[i]['patient']) for i in fit}==set(f['train'])
 pf=read(d/'prototype_fit.json');assert pf['fit_indices']==v['fit_indices']
 if not v['naming_abstained']:assert set(map(int,pf['teacher_mask_sha256']))==fit
 else:assert not pf['teacher_mask_sha256']
 files=sorted((d/'predictions').glob('*.npz'));assert [x.stem for x in files]==[f'{i:04d}' for i in range(2341)]
 proto.append(dict(arm=key,fit_patients=len(f['train']),heldout_patients=len(f['test']),prediction_slices=len(files),cells=len(v['thresholds']),naming_abstained=v['naming_abstained'],liver_prototype_absent=v['liver_prototype_absent']))
for n in ['dense_stage_a.py.guard.json','prototype_stage_a.py.guard.json']:
 g=read(D/n);assert g['label_opens']==0 and not g['blocked_label_attempts']
ledger=read(D/'LABEL_USE_LEDGER_STAGE_A.json');assert ledger['stage_a_label_opens']==ledger['stage_a_label_hashes']==ledger['stage_a_label_downloads']==0 and ledger['stage_b_started'] is False
out=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),passed=True,seal_sha256=sha(seal),files_verified=len(m['files']),dense=checks,prototype_folds=proto,declaration_sha256=m['declaration_sha256'],amendment_sha256=m['amendment_sha256'],label_opens=0,stage_b_started=False,external_data_accessed=False)
with (D/'STAGE_A_VERIFICATION.json').open('x') as f:json.dump(out,f,indent=2)
(D/'STAGE_A_VERIFICATION.sha256').write_text(sha(D/'STAGE_A_VERIFICATION.json')+'  STAGE_A_VERIFICATION.json\n')
with (D/'commands.txt').open('a') as f:f.write(out['utc']+' | python3 audit/round12/prototype_rerun/verify_stage_a_seal.py; generated outputs and image-only metadata only; all sealed hashes, row counts, fold exclusions, code/declaration hashes and zero-label ledgers checked\n')
print(json.dumps(out,indent=2))
