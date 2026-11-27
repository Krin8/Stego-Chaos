"""Seal Round14 outputs; no external image/label access."""
import json,datetime,re
from common import *
start('seal')
assert not (OUT/'MANIFEST.json').exists()
report=(OUT/'REPORT.md').read_text()
for target in re.findall(r'\]\(([^)]+)\)',report):
 if target in ['MANIFEST.json','MANIFEST.sha256']:continue
 assert (OUT/target).is_file(),target
files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in ['MANIFEST.json','MANIFEST.sha256'] and '__pycache__' not in p.parts and 'mplconfig' not in p.parts}
save('MANIFEST.json',dict(timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),status='SEALED — EXPLORATORY / POST-HOC; no tuning',protocol_sha256=sha(OUT/'PROTOCOL.md'),files=files,excluded='Only generated Python bytecode and matplotlib font cache; manifest and its SHA sidecar excluded to avoid circular hashing',MRI_label_opens=0,CT_label_opens=40,earlier_artifacts_read_only=True))
h=sha(OUT/'MANIFEST.json')
with (OUT/'MANIFEST.sha256').open('x') as f:f.write(h+'\n')
for n,h0 in files.items():assert sha(OUT/n)==h0
print(f'SEALED {len(files)} files; manifest SHA-256 {h}')
