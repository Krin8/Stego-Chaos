from pathlib import Path
from datetime import datetime, timezone
import json, hashlib

OUT = Path(__file__).resolve().parent
PARENT = OUT.parent
ROOT = OUT.parents[2]
def now(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(path.read_text())
def digest(path):
    assert not path.stat().st_flags & 0x40000000, f'Online-only: {path}'
    with path.open('rb') as stream: return hashlib.file_digest(stream,'sha256').hexdigest()
def record(name, obj):
    with (OUT/name).open('x') as stream: json.dump(obj,stream,indent=2)
def main():
    seal=OUT/'STAGE_A_SEAL.json'
    assert digest(seal)=='a1548e8776467358024c13ea61e51ddc3b6ea7b91c277abe056fa7167186fee9'
    for rel,h in read(seal)['files'].items(): assert digest(OUT/rel)==h,rel
    old=read(PARENT/'FINAL_MANIFEST.json')
    assert digest(PARENT/'FINAL_MANIFEST.json')==(PARENT/'FINAL_MANIFEST.sha256').read_text().split()[0]
    index='offline_recovery/scoring_input_reads.jsonl'
    assert digest(PARENT/index)==old['files'][index]
    by_sample={r['sample']:r for r in map(json.loads,(PARENT/index).read_text().splitlines())}
    rows=[]
    for seq,g in read(OUT/'predictions/groups.json').items():
        for i,r in enumerate(read(Path(g['records']))):
            orig=by_sample[r['sample_id']]
            path=Path(orig['path'])
            assert path.is_relative_to(ROOT) and path.suffix=='.png'
            rows.append(dict(sequence=seq,patient=str(r.get('patient_id',r.get('patient'))),slice=i,sample=r['sample_id'],path=str(path),expected_sha256=orig['sha256']))
    assert len(rows)==3333 and len({r['path'] for r in rows})==3333
    assert len({r['sample'] for r in rows})==3333
    # Check entire scoring set before first content read, without hydrating it.
    bad=[r['path'] for r in rows if not Path(r['path']).is_file() or Path(r['path']).stat().st_flags & 0x40000000]
    if bad:
        record('STAGE_B_UNAVAILABLE.json',bad)
        raise SystemExit('Unavailable before scoring: '+str(len(bad)))
    with (OUT/'mask_integrity_opens.jsonl').open('x',buffering=1) as log:
        for r in rows:
            actual=digest(Path(r['path']))
            event=dict(**r,utc=now(),purpose='Stage B historical SHA-256 verification',actual_sha256=actual)
            log.write(json.dumps(event)+'\n')
            if actual!=r['expected_sha256']:
                record('MASK_HASH_MISMATCH.json',event)
                raise SystemExit('Mask hash mismatch: '+r['path'])
    record('STAGE_B_INTEGRITY_PASS.json',dict(utc=now(),seal_sha256=digest(seal),sealed_files=len(read(seal)['files']),matched=len(rows),mismatches=0,missing_historical_hashes=0,reference_registry=index,registry_sha256=old['files'][index],events_sha256=digest(OUT/'mask_integrity_opens.jsonl')))
    print('INTEGRITY PASS',len(rows),'mask digests')
if __name__=='__main__': main()
