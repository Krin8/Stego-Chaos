"""Finish the interrupted hash-only phase from completed unit receipts."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / 'external_single_run'
def sha(path):
    if path.stat().st_flags & 0x40000000:
        raise RuntimeError('Still online-only: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

if (OUTPUT/'STAGE_A_SEAL.json').exists():
    raise RuntimeError('Global seal already exists')
auth = json.loads((ROOT/'EXTERNAL_RUN_AUTHORIZATION.json').read_text())
for name,key in [('DECLARED_EXTERNAL.md','declaration_sha256'),('FROZEN_EXTERNAL.md','freeze_sha256'),('EXTERNAL_CASE_LOCK.json','case_lock_sha256')]:
    assert sha(ROOT/name) == auth[key]
launch = json.loads((ROOT/'STAGE_A_LAUNCH.json').read_text())
assert sha(ROOT/'external_stage_a_resilient.py') == launch['runner_sha256']
files = {}
records = []
for complete in sorted(OUTPUT.glob('*/*/COMPLETE.json')):
    d = json.loads(complete.read_text())
    records.append(d['record'])
    files.update(d['files'])
    files[str(complete.relative_to(OUTPUT))] = sha(complete)
assert len(records) == 156
old_records = json.loads((OUTPUT/'records.json').read_text())
assert {r['attempt'] for r in old_records} == {r['attempt'] for r in records}
lock = json.loads((ROOT/'EXTERNAL_CASE_LOCK.json').read_text())
expected = {(c,'CT') for c in lock['selected_ct_cases']} | {(r['case_id'],s) for r in lock['MRI_stress_records'] for s in ['T1DUAL','T2SPIR']}
assert {(r['case_id'],r['route']) for r in records} == expected
for r in records:
    for i in range(r['slices']):
        for arm in (['A1','A2','A3','A4','A5'] if r['route']=='CT' else ['B1','B2','B3']):
            assert f"{r['attempt']}/{i:04d}_{arm}.npz" in files
ledger = json.loads((OUTPUT/'LABEL_USE_LEDGER.json').read_text())
assert all(ledger[k] == 0 for k in ['external_label_opens','external_label_decodes','external_label_hashes'])
assert not ledger['scoring_performed']
for n in ['records.json','LABEL_USE_LEDGER.json','RUNTIME_SUMMARY.json']:
    files[n] = sha(OUTPUT/n)
offline = [str(OUTPUT/n) for n in files if (OUTPUT/n).stat().st_flags & 0x40000000]
(HERE/'FINAL_ONLINE_ONLY.txt').write_text('\n'.join(offline))
if offline:
    raise RuntimeError(f'{len(offline)} files still online-only; see FINAL_ONLINE_ONLY.txt')
def verify(item):
    name,expected_hash = item
    assert sha(OUTPUT/name) == expected_hash, name
with ThreadPoolExecutor(max_workers=8) as pool:
    for count,_ in enumerate(pool.map(verify,files.items()),1):
        if count % 10000 == 0:print('VERIFIED',count,'/',len(files),flush=True)
names=['external_stage_a_resilient.py','external_stage_a.py','external_eval_v32.py','archive_input.py','runtime.py','v31_amended.py','common.py','geometry.py','prototype_helpers.py','refinement_helpers.py']
accepted = {r['attempt'] for r in records}
excluded = [str(p.relative_to(OUTPUT)) for p in OUTPUT.glob('*/*/attempt_*') if str(p.relative_to(OUTPUT)) not in accepted]
seal = dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    declaration_sha256=auth['declaration_sha256'],freeze_sha256=auth['freeze_sha256'],
    case_lock_sha256=auth['case_lock_sha256'],authorization_sha256=sha(ROOT/'EXTERNAL_RUN_AUTHORIZATION.json'),
    readiness_manifest_sha256=auth['readiness_manifest_sha256'],
    label_opens=0,ct_cases=40,mri_volumes=58,completed_case_routes=156,
    excluded_partial_attempts=excluded,source_sha256={n:sha(ROOT/n) for n in names},
    files=files,stage_b_authorized=False,
    recovery=dict(reason='Original final hash check timed out before global seal. User authorized materializing listed outputs. All completed units preserved; hash-only finalization.',
                  predictions_regenerated=0,script_sha256=sha(Path(__file__))))
with (OUTPUT/'STAGE_A_SEAL.json').open('x') as f:json.dump(seal,f,indent=2)
(OUTPUT/'STAGE_A_SEAL.sha256').write_text(sha(OUTPUT/'STAGE_A_SEAL.json')+'\n')
print('GLOBAL_SEAL',sha(OUTPUT/'STAGE_A_SEAL.json'),flush=True)
