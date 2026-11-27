"""Materialize only the user-approved generated output paths. No array decoding."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import datetime
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUT = ROOT / 'audit/round13/external_single_run'
LIST = HERE / 'ONLINE_ONLY_PREDICTIONS.txt'
run_id = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
paths = [(ROOT / line.strip()).resolve() for line in LIST.read_text().splitlines() if line.strip()]
assert len(paths) == len(set(paths))
assert all(p.is_relative_to(OUTPUT) and p.suffix in ('.npz', '.json') for p in paths)
expected = {}
for case_receipt in OUTPUT.glob('*/*/COMPLETE.json'):
    receipt = json.loads(case_receipt.read_text())
    expected.update(receipt['files'])
assert all(str(p.relative_to(OUTPUT)) in expected for p in paths)
(HERE / f'hydration_authorization_{run_id}.json').write_text(json.dumps({
    'user_request': 'make the prediction files listed in ONLINE_ONLY_PREDICTIONS.txt available offline',
    'list_sha256': hashlib.sha256(LIST.read_bytes()).hexdigest(),
    'requested': len(paths), 'ground_truth_access': False, 'array_decoding': False
}, indent=2))

def hydrate(path):
    before = path.stat().st_flags
    try:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b''):
                digest.update(chunk)
        actual = digest.hexdigest()
        matched = actual == expected[str(path.relative_to(OUTPUT))]
        return dict(path=str(path), before=before, after=path.stat().st_flags,
                    sha256=actual, hash_matches=matched,
                    success=matched and not bool(path.stat().st_flags & 0x40000000))
    except OSError as exc:
        return dict(path=str(path), before=before, success=False,
                    error=repr(exc), after=path.stat().st_flags)

pending = paths
results = {}
with (HERE / f'hydration_receipts_{run_id}.jsonl').open('x', buffering=1) as log:
    for attempt in range(1, 4):
        if not pending:
            break
        print('ATTEMPT', attempt, 'FILES', len(pending), flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = {pool.submit(hydrate, p): p for p in pending}
            for count, future in enumerate(as_completed(futures), 1):
                result = future.result()
                result['attempt'] = attempt
                log.write(json.dumps(result) + '\n')
                results[result['path']] = result
                if result.get('hash_matches') is False:
                    raise RuntimeError('Output hash mismatch: ' + result['path'])
                if count % 100 == 0 or count == len(pending):
                    print('CHECKED', count, '/', len(pending), 'SUCCEEDED',
                          sum(r['success'] for r in results.values()), flush=True)
        pending = [p for p in paths if not results[str(p)]['success']]
remaining = [str(p) for p in paths if p.stat().st_flags & 0x40000000]
summary = dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               requested=len(paths), hash_verified=sum(r['success'] for r in results.values()),
               remaining_online_only=remaining,
               errors=[r for r in results.values() if not r['success']],
               label_opens=0, predictions_decoded=0, pinned_in_drive_ui=False)
(HERE / f'hydration_result_{run_id}.json').write_text(json.dumps(summary, indent=2) + '\n')
print('FINISHED', 'verified', summary['hash_verified'], 'online_only', len(remaining), flush=True)
