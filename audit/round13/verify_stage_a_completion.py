"""Verify Stage A metadata/hashes only; never load images, labels, or prediction arrays."""
from pathlib import Path
import json,hashlib,time,os,sys,datetime
P=Path(__file__).resolve().parent;O=P/'external_single_run'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def run():
 pid=int(sys.argv[1])
 while True:
  try:os.kill(pid,0)
  except ProcessLookupError:break
  time.sleep(5)
 seal=O/'STAGE_A_SEAL.json'
 if not seal.exists():
  (P/'STAGE_A_STOPPED.json').write_text(json.dumps(dict(status='STOPPED_WITHOUT_GLOBAL_SEAL',timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed_units=len(list(O.glob('*/*/COMPLETE.json'))),log=str(P/'STAGE_A_EXECUTION.log'),action='Preserve partial attempts; inspect exact error before authorized interrupted-unit restart',stage_b_authorized=False),indent=2)+'\n')
  print('STOPPED_WITHOUT_GLOBAL_SEAL',flush=True);return
 d=json.loads(seal.read_text());a=json.loads((P/'EXTERNAL_RUN_AUTHORIZATION.json').read_text())
 assert sha(seal)==(O/'STAGE_A_SEAL.sha256').read_text().strip()
 assert sha(P/'DECLARED_EXTERNAL.md')==a['declaration_sha256']==d['declaration_sha256']
 assert sha(P/'FROZEN_EXTERNAL.md')==a['freeze_sha256']==d['freeze_sha256']
 assert sha(P/'EXTERNAL_CASE_LOCK.json')==a['case_lock_sha256']==d['case_lock_sha256']
 assert sha(P/'EXTERNAL_RUN_AUTHORIZATION.json')==d['authorization_sha256']
 for n,h in d['source_sha256'].items():assert sha(P/n)==h,n
 for n,h in d['files'].items():assert sha(O/n)==h,n
 rec=json.loads((O/'records.json').read_text());lock=json.loads((P/'EXTERNAL_CASE_LOCK.json').read_text())
 expected={(c,'CT') for c in lock['selected_ct_cases']}|{(r['case_id'],s) for r in lock['MRI_stress_records'] for s in ['T1DUAL','T2SPIR']}
 assert {(r['case_id'],r['route']) for r in rec}==expected and len(rec)==156
 for r in rec:
  arms=['A1','A2','A3','A4','A5'] if r['route']=='CT' else ['B1','B2','B3']
  for i in range(r['slices']):
   for arm in arms:assert f"{r['attempt']}/{i:04d}_{arm}.npz" in d['files']
 ledger=json.loads((O/'LABEL_USE_LEDGER.json').read_text());assert all(ledger[k]==0 for k in ['external_label_opens','external_label_decodes','external_label_hashes'])
 accesses=[]
 for path in P.glob('external_stage_a_*_access.json'):
  access=json.loads(path.read_text());assert access['label_files_opened']==0 and access['network_connections']==0
  assert not access['blocked_reads'],path
  accesses.append(dict(path=str(path),sha256=sha(path)))
 assert accesses,'Missing runtime access ledger'
 runtime=json.loads((O/'RUNTIME_SUMMARY.json').read_text())
 totals={s:sum(r['slices'] for r in rec if r['route']==s) for s in ['CT','T1DUAL','T2SPIR']}
 result=dict(status='STAGE_A_SEALED_AND_VERIFIED_STOPPED_BEFORE_STAGE_B',timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),seal_sha256=sha(seal),files_verified=len(d['files']),case_routes_verified=len(rec),slices_by_route=totals,label_opens=0,label_decodes=0,label_hashes=0,stage_b_authorized=False,excluded_partial_attempts=d['excluded_partial_attempts'],runtime_access_ledgers=accesses,amortized_arm_seconds=runtime['amortized_arm_seconds'])
 with (P/'STAGE_A_COMPLETION_VERIFIED.json').open('x') as f:json.dump(result,f,indent=2)
 lines=['# Stage A complete — STOP before Stage B','',f"Global seal SHA-256: `{sha(seal)}`",'',f"40 CT cases, 58 MRI volumes through both frozen routes; {len(rec)} completed case-route units. All {len(d['files'])} output hashes verified.",f"Slices by route: {totals}.",'External label opens, decodes and hashes: 0. No scoring or reference comparison performed. Stage B requires separate user approval.','',f"Excluded partial attempts: {d['excluded_partial_attempts']}",'','Per-arm amortized runtime (seconds; shared forwards allocated, archive decode/output-write time excluded):']
 lines.extend(f'- {k}: {v:.3f}' for k,v in sorted(runtime['amortized_arm_seconds'].items()))
 lines.extend(['',f'Prediction seal: `{seal}`',f'Runtime ledger: `{O/"RUNTIME_SUMMARY.json"}`',f'Label ledger: `{O/"LABEL_USE_LEDGER.json"}`'])
 with (P/'STAGE_A_COMPLETION.md').open('x') as f:f.write('\n'.join(lines)+'\n')
 print(json.dumps(result),flush=True)
if __name__=='__main__':run()
