"""Summarize historical text ledgers only; never reads label arrays."""
import hashlib,json,re,shutil
from datetime import datetime,timezone
from pathlib import Path
R=Path('/Users/navneetbavineni/STEGO').resolve()
O=R/'audit/round16/stageB_v2'
inputs={}
def read(p):
 p=Path(p);s=p.stat()
 if s.st_flags & 0x40000000:raise RuntimeError('online-only: '+str(p))
 if p.suffix not in ('.json','.jsonl','.txt','.md','.py'):raise RuntimeError('Not text metadata')
 b=p.read_bytes();inputs[str(p)]=hashlib.sha256(b).hexdigest();return b.decode()
def js(p):return json.loads(read(p))
def write(name,d):
 p=O/name
 if p.exists():raise RuntimeError('Preserve existing evidence '+name)
 p.write_text(json.dumps(d,indent=2)+'\n');return p
free=shutil.disk_usage('/Users/navneetbavineni/stego_scratch/round16/stageB_v2').free
assert free>=15*2**30
split=js(R/'audit/round15/SPLIT_MANIFEST.json')
sets={}
for name in ['TEST','DEVELOPMENT','locked-size-shift']:
 p=R/'audit/round15'/f'{name}.txt';s=read(p)
 assert inputs[str(p)]==split['case_list_hashes'][name]
 sets[name]=set(re.findall(r'amos_\d{4}',s))
assert len(sets['TEST'])==80 and len(sets['DEVELOPMENT'])==128
p13=R/'audit/round13/stage_b_ct/label_access.jsonl'
p14=R/'audit/round14/access.jsonl'
e13=[json.loads(l) for l in read(p13).splitlines() if l]
e14=[json.loads(l) for l in read(p14).splitlines() if l]
events={
 'Round13 StageB CT':[e for e in e13 if e.get('action')=='label_member_open'],
 'Round14':[e for e in e14 if e.get('kind')=='label' and e.get('action')=='member_open']}
case_sets={k:set(e.get('case_id',e.get('case')) for e in v) for k,v in events.items()}
s13=js(R/'audit/round13/stage_b_ct/LABEL_USE_LEDGER.json')
s14=js(R/'audit/round14/LABEL_USE_LEDGER.json')
assert case_sets['Round13 StageB CT']==set(s13['case_members'])
assert len(events['Round13 StageB CT'])==s13['Stage_B_CT_label_opens']==40
assert len(events['Round14'])==s14['CT_label_opens']==40
assert case_sets['Round13 StageB CT']==case_sets['Round14']
assert s13['MRI_external_label_opens']==s14['MRI_label_opens']==0
allcases=set.union(*case_sets.values())
synthetic=read(R/'audit/round13/stage_b_ct/test_io_guard.py')
assert "r.ARCHIVE=root/'synthetic.zip'" in synthetic and 'labels=np.zeros((512,512,2),np.uint8)' in synthetic
synthetic_events=read(R/'audit/round13/stage_b_ct/synthetic_io/label_access.jsonl')
scan=js(O/'HISTORICAL_LOCAL_SCAN.json')
pending=[]
for rel in ['audit/round13/LABEL_USE_LEDGER.json','audit/round13/mri_orientation.log','audit/round13/conversion_regression_access.json','audit/round13/history_before_mri_stress_amendment/DECLARATION_MANIFEST.json']:
 p=R/rel;st=p.stat()
 if st.st_flags&0x40000000:pending.append(dict(path=str(p),flags=st.st_flags,bytes=st.st_size,contents_read=False))
rows=[]
for case in sorted(sets['TEST']|sets['DEVELOPMENT']):
 rows.append(dict(case_id=case,split='TEST' if case in sets['TEST'] else 'DEVELOPMENT',documented_tasks=[k for k,v in case_sets.items() if case in v]))
result=dict(utc=datetime.now(timezone.utc).isoformat(),status='INCOMPLETE: missing historical records; selection blocked',
 scope='Local historical metadata/ledgers only; not proof of absence in unavailable or unrecorded history',
 producer=str(Path(__file__).resolve()),counts=dict(records_scanned=len(scan['files']),records_with_AMOS_ids=len(scan['hits']),
 documented_unique_label_cases=len(allcases),documented_development_cases=len(allcases&sets['DEVELOPMENT']),documented_test_cases=len(allcases&sets['TEST']),
 documented_outside_development_cases=len(allcases-sets['DEVELOPMENT'])),
 tasks={k:dict(open_events=len(events[k]),unique_cases=len(v),cases=sorted(v)) for k,v in case_sets.items()},
 test_hits=sorted(allcases&sets['TEST']),cases=rows,pending_records=pending,
 synthetic_exclusion=dict(case_id='amos_0001',reason='test_io_guard.py constructs a two-slice synthetic NIfTI and redirects archive to synthetic.zip; not an AMOS cohort label read',source=str(R/'audit/round13/stage_b_ct/test_io_guard.py')),
 input_hashes=inputs,label_opens_this_resumption=dict(DEVELOPMENT=0,TEST=0,MRI=0),free_GiB=free/2**30)
if result['test_hits']:result['status']='STOP: documented TEST-label access'
write('HISTORICAL_AUDIT_PARTIAL.json',result)
write('LABEL_USE_LEDGER_PREFLIGHT.json',dict(utc=result['utc'],stage='Stage B v2 preflight',historical_audit='incomplete',DEVELOPMENT_label_opens=0,TEST_label_opens=0,MRI_label_opens=0,selection_started=False,all_slice_inference_started=False,notes='Only historical text logs/manifests and synthetic test source read. No label array opened or hashed.'))
report='''# Round 16 Stage B v2 — preflight status\n\nThe user clarification is recorded and hashed: liver-only sensitivity uses outer-training every-third slices for selection, then held-out sampled-slice OOF reporting. It creates no new fits, all-slice predictions or teachers.\n\n## Completed\n\n- Stage A v2 seal verified: 4,017 output files and 768 feature-cache files.\n- All five bound declaration hashes match. Addendum 5 remains unchanged.\n- Regression replay: 90/90 masks exact; zero differing pixels.\n- Local Round 13 and Round 14 event ledgers each document 40 CT case label opens, the same 40 unique cases. All 40 belong to DEVELOPMENT; none belongs to the locked TEST list. This is a partial finding, not clearance of the complete historical audit.\n- The apparent amos_0001 scorer event is synthetic: test_io_guard.py constructs its label volume in synthetic.zip.\n\n## Stopped before label opening\n\nFour historical metadata/log files are still online-only (stat flags only; contents not read):\n\n'''+''.join('- `'+x['path']+'`\n' for x in pending)+'''\nThe complete historical gate remains INCOMPLETE. No selection, all-slice inference or scoring has begun. DEVELOPMENT, TEST and MRI label opens in this resumption are all zero. No declarations, earlier artifacts or predictions were changed.\n\nEvidence: V2_VERIFICATION.json, HISTORICAL_LOCAL_SCAN.json, HISTORICAL_AUDIT_PARTIAL.json, LABEL_USE_LEDGER_PREFLIGHT.json, SENSITIVITY_CLARIFICATION.json.\n'''
(O/'STATUS.md').write_text(report)
paths=[O/'HISTORICAL_AUDIT_PARTIAL.json',O/'LABEL_USE_LEDGER_PREFLIGHT.json',O/'STATUS.md',Path(__file__).resolve()]
write('PREFLIGHT_STATUS_MANIFEST.json',dict(utc=result['utc'],files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},status=result['status']))
print(json.dumps(dict(counts=result['counts'],pending=len(pending),test_hits=result['test_hits'],free_GiB=result['free_GiB'],status=result['status'])))
