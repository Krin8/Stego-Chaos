"""Filesystem metadata only, except for the resident, image-only CT record list."""
import collections
import json
from pathlib import Path
d = Path(__file__).resolve().parent
root = d.parents[1]
def status(p):
    if not p.exists():
        return 'missing'
    return 'online-only' if p.stat().st_flags & 0x40000000 else 'resident'
records = root/'audit/naming/image_records.json'
assert status(records) == 'resident'
rows = json.loads(records.read_text())
source = collections.Counter()
gaps = []
for r in rows:
    pair = tuple(status(Path(r[k])) for k in ('image','dicom'))
    source[(r['split'],*pair)] += 1
    if 'resident' not in pair:
        gaps.append({k:r[k] for k in ('sample_id','patient','split','image','dicom')})
paths = ['round7/FINAL_MANIFEST.json','round7/CT_448/k8_s0/centers.npy','round7/CT_448/k8_s0/fit.json','round5/phaseB/V12_features.npy','round5/round5_manifest.json','round9/STAGE_A_SEAL_AMENDED.json','round9/AMENDED_FOLDS.json','round11/v31_amended.py','naming/inductive_s0_naming.json','final_pipeline_n3/inductive_seed0_centers.npy','improve/B2_448_features.npy']
for seq,mode in [('T1DUAL','original'),('T2SPIR','repaired')]:
    paths.extend([f'round5/phaseB/mri/{seq}/{mode}/V12_features.npy',f'round6_mri/{seq}/records.json'])
for group in ['CT_448','T1DUAL_448','T2SPIR_448']:
    paths.extend('round9/amended/'+group+'/'+x for x in ['index.json','ensemble_probabilities.npy','records.json','ensemble_text.npy'])
(d/'input_availability.json').write_text(json.dumps(dict(paths={p:status(root/'audit'/p) for p in paths},image_sources=[dict(split=x[0],image=x[1],dicom=x[2],count=n) for x,n in sorted(source.items())],unavailable_image_and_dicom=gaps),indent=2)+'\n')
