from pathlib import Path
import json,hashlib,datetime,ast
import numpy as np
P=Path(__file__).resolve().parent;A=P/'amended'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
seal=read(P/'STAGE_A_SEAL_AMENDED.json');assert all(sha(P/n)==h for n,h in seal['files'].items());assert all(sha(Path(n))==h for n,h in seal['reused'].items())
rows=read(A/'PATIENT_RESULTS.json');assert len(rows)==16000
for r in rows:
 tp,fp,fn=r['tp'],r['fp'],r['fn'];assert abs(r['iou']-tp/max(1,tp+fp+fn))<1e-12;assert abs(r['dice']-2*tp/max(1,2*tp+fp+fn))<1e-12
cv=read(A/'NESTED_CV.json');frozen=read(P/'FROZEN_V31.json');cells=[(s,t) for s in [.5,1.,2.] for t in [.4,.5,.6]]
def tie(c):return(abs([.5,1,2].index(c[0])-1)+abs([.4,.5,.6].index(c[1])-1),-c[0],-c[1])
for seq,v in cv.items():
 rr=[r for r in rows if r['group']==seq+'_448' and r['kind']=='F1' and r['scale']=='native'];pids=sorted({r['patient'] for r in rr},key=int);orgs=sorted({r['organ'] for r in rr})
 def objective(cell,p):return np.mean([next(r['iou'] for r in rr if r['arm']==f'base_s{cell[0]:g}_t{cell[1]:g}' and r['patient']==p and r['organ']==o) for o in orgs])
 def choice(pp):return sorted(cells,key=lambda c:(-np.mean([objective(c,p) for p in pp]),*tie(c)))[0]
 allc=choice(pids);assert allc==(v['all20_selected']['scale_multiplier'],v['all20_selected']['threshold']);seen=[];d={}
 for fold in v['folds']:
  assert not set(fold['train'])&set(fold['test']);assert set(fold['train'])|set(fold['test'])==set(pids);c=choice(fold['train']);assert c==(fold['scale_multiplier'],fold['threshold']);seen+=fold['test']
  for p in fold['test']:d[p]=100*(objective(c,p)-objective((1.,.5),p))
 assert sorted(seen,key=int)==pids
 dv=np.array([d[p] for p in pids]);rng=np.random.default_rng(20261015);ci=np.percentile(dv[rng.integers(0,20,(10000,20))].mean(1),[.5,99.5]);assert np.allclose(ci,v['gate']['ci99'],atol=1e-10);assert abs(dv.mean()-v['gate']['gain_points'])<1e-10
 differs=sum((q['scale_multiplier'],q['threshold'])!=allc for q in v['folds']);gate=dv.mean()>=2 and ci[0]>0 and differs<3;assert bool(gate)==v['gate_pass'];expect=allc if gate else (1.,.5);assert expect==(frozen['settings'][seq]['scale_multiplier'],frozen['settings'][seq]['threshold'])
assert read(A/'stageA_ledger.json')['labels_read'] is False
assert not any(r['label'] for r in read(A/'stageA_ledger.json')['reads'])
assert read(A/'stageB_scoring_ledger.json')['started']>seal['timestamp']
assert read(A/'FAILURE_ANALYSIS.json')['frozen_contract_unchanged'] is True
assert read(A/'FAILURE_ANALYSIS.json')['kidney_winners']==read(A/'FAILURE_ANALYSIS_DISPLAY.json')['kidney_winners']
assert read(P/'EXTERNAL_DRY_RUN_VERIFICATION.json')['image_or_label_accesses']==0
dry=read(P/'external_dry_run_verified/DRY_RUN.json');assert dry['label_files_opened']==[] and dry['external_data_run'] is False
assert sha(P.parents[1]/'audit/round8/external_eval.py')==read(P.parents[1]/'audit/round8/FINAL_MANIFEST.json')['files']['external_eval.py']
report=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),sealed_files_verified=len(seal['files']),reused_files_verified=len(seal['reused']),patient_rows_checked=len(rows),independent_fold_selection_and_bootstrap='PASS',freeze_gate='PASS',label_boundary='PASS',round8_external_source_unchanged=True,dry_run='PASS schema/contract only; no pixels/labels/external data')
with (P/'VERIFICATION_COMPLETE.json').open('x') as f:json.dump(report,f,indent=2)
files={}
for p in P.rglob('*'):
 if not p.is_file():continue
 rel=p.relative_to(P)
 if rel.parts[0] in ['T1DUAL_448','mpl'] or any(x.startswith(('tmp','torchinductor')) or x in ['.cache','__pycache__'] for x in rel.parts):continue
 if p.name in ['FINAL_MANIFEST.json','FINAL_MANIFEST.sha256','completion.log','verify_final.log','verify_final_command.json','FINAL_MANIFEST_COMPLETE.json','FINAL_MANIFEST_COMPLETE.sha256','verify_final_complete.log']:continue
 files[str(rel)]=sha(p)
with (P/'FINAL_MANIFEST_COMPLETE.json').open('x') as f:json.dump(dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files,excluded_superseded_attempt=['T1DUAL_448/*'],stageA_seal_sha256=sha(P/'STAGE_A_SEAL_AMENDED.json'),frozen_sha256=sha(P/'FROZEN_V31.md'),status='exploratory; label-free inference with label-assisted development choices',unverified=dry['unverified']),f,indent=2)
with (P/'FINAL_MANIFEST_COMPLETE.sha256').open('x') as f:f.write(sha(P/'FINAL_MANIFEST_COMPLETE.json')+'  FINAL_MANIFEST_COMPLETE.json\n')
print(json.dumps(report,indent=2),flush=True)
