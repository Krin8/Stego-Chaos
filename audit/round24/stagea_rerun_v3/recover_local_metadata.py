"""Rebuild byte-identical offline metadata from local sealed receipts. No downloads."""
import hashlib
import json
from pathlib import Path
here=Path(__file__).resolve().parent
audit=here.parent
scratch=Path.home()/'stego_scratch'
def local(p):
    if not p.is_file() or p.stat().st_flags & 0x40000000:raise RuntimeError('Missing local input '+str(p))
    return p
def sha(p):
    with local(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checked(data,h,p):
    if hashlib.sha256(data).hexdigest()!=h:raise RuntimeError('Reconstruction differs for '+str(p))
    p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(data)
def load(p):return json.loads(local(p).read_bytes())
def online(p):return bool(p.stat().st_flags&0x40000000)
gdir=audit/'N2_GEOMETRY_RECEIPTS';clone=here/'verified_geometry_receipts'
template=load(gdir/'amos_0006.json')
soft=load(audit/'NDENSE_SOFT_SCORES_AMEND4_PARTIAL_MANIFEST.json')
for r in load(audit/'N2_GEOMETRY_PARTIAL_MANIFEST.json')['cases']:
    c=r['case'];p=gdir/(c+'.json');side=p.with_suffix('.sha256')
    if online(p):
        w=scratch/'round16_v2/features_third'; roi=scratch/'round17/roi_features'
        meta=load(w/(c+'.json')); d=template.copy()
        d.update(case=c,raw_image_sha256=meta['image_member_sha256'],W_metadata_sha256=sha(w/(c+'.json')),R_metadata_sha256=sha(roi/(c+'.json')),W_geometry_sha256=sha(w/(c+'_geometry.npy')),W_body_sha256=sha(w/(c+'_body.npy')),z_indices=meta['z_indices'],rows=len(meta['z_indices']),output_sha256=sha(scratch/'round24/n2_geometry'/(c+'.npz')))
        d.pop('receipt_sha256')
        d['receipt_sha256']=hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        data=(json.dumps(d,indent=2,sort_keys=True)+'\n').encode()
    else:data=local(p).read_bytes()
    checked(data,r['receipt_sha256'],clone/p.name)
    expected=(r['receipt_sha256']+'  '+p.name+'\n').encode()
    if not online(side) and local(side).read_bytes()!=expected:raise RuntimeError(side)
    (clone/side.name).write_bytes(expected)
for u in soft['units']:
    p=Path(u['path'])
    if not online(p):continue
    f=u['fold'];arm=u['arm'];records=[]
    droot=scratch/f'round24/candidate_ndense_soft_scores_amend4/fold_{f}/{arm}'
    for c in sorted(droot.glob('amos_*')):
        for b in (0,100,200,300,500,1000):
            for k in (16,32,48):records.append(load(c/f'batch{b:04d}_K{k}.json'))
    unit=dict(schema='Round24 N-dense soft probability partial image-only unit',fold=f,arm=arm,case_count=128,map_count=len(records),maps=records,elapsed_seconds=u['elapsed_seconds'],labels_opened=0,test_features_opened=0,mri_opened=0)
    checked((json.dumps(unit,sort_keys=True)+'\n').encode(),u['index_sha256'],here/'verified_prior_soft_indexes'/p.name)
    print('Reproduced',p.name,flush=True)
print('Verified 128 geometry receipts and checksum references')
