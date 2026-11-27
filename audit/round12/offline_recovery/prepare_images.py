"""Retrieve and hash only the image-only dependencies named by frozen records."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent;root=here.parents[2]
a=root/'audit'
paths=[a/n for n in ['naming/transductive_s0_centers.npy','naming/patch_centres_xy.npy','round7/text_embeddings.npy','round9/common.py','round9/FINAL_MANIFEST_COMPLETE.json','round9/FINAL_MANIFEST_COMPLETE.sha256','round5/phaseB/extraction_manifest.json']]
for g in ('T1DUAL','T2SPIR'):
    rr=json.loads((a/'round9/amended'/f'{g}_448/records.json').read_text())
    for r in rr:
        p=Path(r['dicom']).resolve()
        assert p.is_relative_to(root) and p.suffix.lower()=='.dcm' and 'OutPhase' not in str(p)
        paths.append(p)
def check(p):
    try:
        with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        return dict(path=str(p),digest=sha,resident=not bool(p.stat().st_flags&0x40000000))
    except OSError as e:return dict(path=str(p),error=str(e))
with (here/'additional_image_inputs.jsonl').open('x',buffering=1) as log,ThreadPoolExecutor(10) as pool:
    for r in pool.map(check,paths):log.write(json.dumps(r)+'\n')
