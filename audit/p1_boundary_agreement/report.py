import json
import hashlib
from pathlib import Path
out=Path(__file__).resolve().parent
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(path.read_text())
r=read(out/'results.json');s=read(out/'seal.json')
assert len(s['cases'])==128 and all(sha(out/'predictions'/f'{c}.npz')==v['sha256'] for c,v in s['cases'].items())
logs=[json.loads(t)['case'] for t in (out/'label_reads.jsonl').read_text().splitlines()]
assert len(logs)==128 and set(logs)==set(s['cases'])
assert sha(out/'run.py')==s['code'] and sha(out/'DECLARED.md')==s['declaration']
lines=['# Boundary refinement with a frozen STEGO P1 head','',
'Every third axial slice, 128 AMOS development CT cases. Direct prompt + F1 supplied every starting mask. The original optimized P1 head compared features at corresponding body locations across adjacent sampled slices. A pixel could flip only near the existing contour, when both surrounding masks agreed on the opposite label and both P1 feature similarities exceeded or equalled their slice-pair medians. The baseline and both controls received the identical 3D largest-component step. The frozen B12 and P1 arms used the same spatial rule and per-pair median calibration. Each representation computes its own similarity values.','',
'| Pipeline | Mean case liver IoU (%) | Mean case spleen IoU (%) |','|---|---:|---:|']
names={'direct':'Direct prompts + F1 + 3D cleanup','agreement':'Boundary agreement only','B12':'Boundary agreement with frozen B12 features','P1':'Boundary agreement with trained P1 features'}
for n,label in names.items(): lines.append(f"| {label} | {r['liver']['iou'][n]:.4f} | {r['spleen']['iou'][n]:.4f} |")
lines+=['','## Paired gains from the P1 variant','','Differences in percentage points; case-paired bootstrap 99% intervals with 10,000 resamples, seed 20261124.','']
for ref in ['direct','agreement','B12']:
    for organ in ['liver','spleen']:
        a=r[organ]['contrasts'][ref];lo,hi=a['ci']
        lines.append(f"- {organ.capitalize()}, P1 minus {names[ref]}: {a['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}], {a['improved']}/128 cases improved.")
lines+=['','Predictions were sealed before reading derived development targets. The baseline masks and per-case baseline confusion counts reproduced exactly. No training or tuning in this run. Earlier direct-prompt thresholds were label-assisted development choices. These are exploratory results on previously used cases. The experiment did not evaluate all-slice inference, the locked test set, or MRI.','']
(out/'REPORT.md').write_text('\n'.join(lines))
files=['DECLARED.md','DECLARED.sha256','run.py','report.py','seal.json','results.json','per_case.json','label_reads.jsonl','REPORT.md']
(out/'MANIFEST.json').write_text(json.dumps({n:sha(out/n) for n in files},indent=2)+'\n')
