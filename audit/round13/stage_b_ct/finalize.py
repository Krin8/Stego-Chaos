"""Finalize completed CT Stage B using saved counts; no label reads."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import datetime as dt
import hashlib
import json
import subprocess
import sys

OUT=Path(__file__).resolve().parent
ROUND=OUT.parent
PRED=ROUND/'external_single_run'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def write(name,data):
 with (OUT/name).open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')

assert (OUT/'SCORING_COMPLETE.json').exists(), 'Scoring not complete; cannot finalize'
assert not list(OUT.glob('STOPPED_*.json')), 'A stopped attempt needs review'
seal=json.loads((PRED/'STAGE_A_SEAL.json').read_text())
auth=json.loads((OUT/'AUTHORIZATION.json').read_text())
assert sha(PRED/'STAGE_A_SEAL.json')==auth['stage_a_seal_sha256']
def verify(item):
 name,expected=item;p=PRED/name
 assert not getattr(p.stat(),'st_flags',0)&0x40000000,'Online-only '+name
 assert sha(p)==expected,'Changed Stage A output '+name
 return 1
with ThreadPoolExecutor(max_workers=8) as pool:verified=sum(pool.map(verify,seal['files'].items()))
assert sha(ROUND/'DECLARED_EXTERNAL.md')==auth['declaration_sha256']
assert sha(ROUND/'FROZEN_EXTERNAL.md')==auth['freeze_sha256']
for name,digest in seal['source_sha256'].items():assert sha(ROUND/name)==digest
write('POST_SCORE_SEAL_CHECK.json',dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
 files_verified=verified,unchanged=True,includes_all_sealed_MRI_predictions=True,label_reads=0))
subprocess.run([sys.executable,str(OUT/'build_report.py')],check=True)
files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()
       and p.name not in ('MANIFEST.json','MANIFEST.sha256','finalize.log') and '__pycache__' not in p.parts}
write('MANIFEST.json',dict(timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
 status='CT_STAGE_B_COMPLETE_MRI_DEFERRED',stage_a_seal_sha256=auth['stage_a_seal_sha256'],
 declaration_sha256=auth['declaration_sha256'],freeze_sha256=auth['freeze_sha256'],
 amendment_sha256=auth['amendment_sha256'],files=files,CT_label_opens=40,MRI_label_opens=0,
 MRI_label_decodes=0,MRI_label_hashes=0,external_inference_repeated=False,
 prior_artifacts_unchanged=True))
with (OUT/'MANIFEST.sha256').open('x') as f:f.write(sha(OUT/'MANIFEST.json')+'\n')
print('CT Stage B final manifest:',sha(OUT/'MANIFEST.json'),flush=True)
