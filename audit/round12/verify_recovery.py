"""Resume-time gate. This program inspects metadata and existing byte-read receipts only."""
import hashlib,json,os
from pathlib import Path
out=Path(__file__).resolve().parent
old=out/'availability_20261102T184108Z'
rec=out/'offline_recovery'
tag=out/'availability_after_recovery';tag.mkdir(exist_ok=True)
src=out/'check_inputs.py'
exec(compile(src.read_text().replace("(d/'input_availability.json').write_text","(dest/'input_availability.json').write_text"),str(src),'exec'),{'__file__':str(src),'dest':tag})
expected={str(Path(line.split('\t')[-1]).resolve()) for x in old.glob('*.txt') for line in x.read_text().splitlines() if line and not line.startswith('#')}
log=sorted(rec.glob('20*.jsonl'))[-1]
rows=[json.loads(l) for l in log.read_text().splitlines()]
assert len(expected)==len(rows) and expected=={r['path'] for r in rows}
extra=[json.loads(l) for l in (rec/'additional_image_inputs.jsonl').read_text().splitlines()]
assert len(extra)==999
a=json.loads((tag/'input_availability.json').read_text())
bad=[r['path'] for r in rows+extra if 'error' in r or not r.get('resident') or Path(r['path']).stat().st_flags&0x40000000]
ok=not bad and not a['unavailable_image_and_dicom'] and all(s=='resident' for s in a['paths'].values()) and all(r['ok'] for r in rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
print('listed:',len(rows),'additional:',len(extra),'remaining:',len(bad),'pass:',ok,flush=True)
(tag/'gate.json').write_text(json.dumps(dict(passed=ok,listed=len(rows),additional=len(extra),remaining=bad,receipts={x.name:sha(x) for x in [log,rec/'additional_image_inputs.jsonl']}),indent=2))
assert ok,bad
