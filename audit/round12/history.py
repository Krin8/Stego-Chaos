"""Index locally available protocol evidence; never open source masks or predictions."""
import re, json, hashlib
from pathlib import Path
from collections import Counter
d=Path(__file__).resolve().parent
audit=d.parent
out=[]
pat=re.compile(r'validation|val[- ]?4|472|all.?20|labels? (?:opened|read)|ground.truth|no masks|label.use|orchestrator',re.I)
for p in sorted(audit.rglob('*.md')):
    if d in p.parents or p.name=='AUDIT.md' or p.stat().st_size>4_000_000 or any(s in p.parts for s in ('node_modules','.cache','.git','site-packages')):continue
    rel=str(p.relative_to(audit))
    if p.stat().st_flags & 0x40000000:
        out.append(dict(path=rel,status='online-only'));continue
    b=p.read_bytes();lines=b.decode(errors='replace').splitlines()
    matches=[{'line':i,'excerpt':s[:550]} for i,s in enumerate(lines,1) if pat.search(s)]
    if matches:out.append(dict(path=rel,status='resident',sha256=hashlib.sha256(b).hexdigest(),matches=matches))
(d/'historical_report_index.json').write_text(json.dumps(out,indent=1)+'\n')
p=audit/'eagle_r2b/val_label_reads.jsonl'
assert not p.stat().st_flags & 0x40000000
counts=Counter(str(r['patient']) for r in map(json.loads,p.read_text().splitlines()) if 'patient' in r)
(d/'r2b_verified_row_reads.json').write_text(json.dumps(dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),by_patient=counts),indent=2)+'\n')
