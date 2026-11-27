"""Post-seal scoring input checksums. Fetch only ground truth used by Stage B."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json,hashlib
here=Path(__file__).resolve().parent;out=here.parent;a=out.parent
gate=out/'STAGE_A_SEAL.json'
assert hashlib.sha256(gate.read_bytes()).hexdigest()=='1020b9c8b993048991534a97503a2a0e27e098cc0c48b69838e273ce3b00c928'
rr=json.loads((a/'improve/metadata.json').read_text())['records']+json.loads((a/'mri/phase0_label_records.json').read_text())
def read_file(r):
    p=Path(r['mask']).resolve(strict=True)
    assert p.suffix.lower()=='.png' and p.is_relative_to(a.parent)
    with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(utc=datetime.now(timezone.utc).isoformat(),sample=r['sample_id'],path=str(p),sha256=h,usage='Stage B scoring input verification',label_read=True)
with (here/'scoring_input_reads.jsonl').open('x',buffering=1) as log,ThreadPoolExecutor(12) as workers:
    for job in as_completed([workers.submit(read_file,r) for r in rr]):log.write(json.dumps(job.result())+'\n')
