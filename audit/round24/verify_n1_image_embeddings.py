"""Verify the ten image-only N1 crop embedding units against their receipts."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
AUD=ROOT/'audit/round24'
SCR=Path.home()/'stego_scratch/round24'
OUT=SCR/'n1_image_embeddings'
MAN=AUD/'N1_IMAGE_EMBEDDINGS_PARTIAL_MANIFEST.json'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()

def canon_sha(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    msha=sha(MAN)
    side=(AUD/'N1_IMAGE_EMBEDDINGS_PARTIAL_MANIFEST.sha256').read_text().split()[0]
    if msha!=side: raise RuntimeError('global manifest sidecar mismatch')
    m=json.loads(MAN.read_text())
    expected={f'fold_{f}_{a}' for f in range(5) for a in ('W','R')}
    if {u['unit'] for u in m['units']}!=expected or m.get('unit_count')!=10: raise RuntimeError('unit set/count mismatch')
    if any(m.get(k)!=0 for k in ('labels_opened','test_features_opened','mri_opened')): raise RuntimeError('manifest reports forbidden access')
    checks=[]
    for u in m['units']:
        tag=u['unit']; out=OUT/f'{tag}.npz'; recp=OUT/f'{tag}.json'; sidep=OUT/f'{tag}.sha256'
        got=sha(out)
        if got!=u['sha256'] or got!=sidep.read_text().split()[0]: raise RuntimeError(f'array hash mismatch: {tag}')
        if sha(recp)!=u['receipt_sha256']: raise RuntimeError(f'receipt hash mismatch: {tag}')
        rec=json.loads(recp.read_text()); claimed=rec.pop('receipt_sha256','')
        if canon_sha(rec)!=claimed: raise RuntimeError(f'receipt internal hash mismatch: {tag}')
        if rec.get('embedding_npz_sha256')!=got or rec.get('labels_opened')!=0 or rec.get('test_features_opened')!=0 or rec.get('mri_opened')!=0:
            raise RuntimeError(f'provenance mismatch: {tag}')
        cand=SCR/'n1_candidates'/f'{tag}.npz'
        if sha(cand)!=rec.get('candidate_npz_sha256'): raise RuntimeError(f'candidate cross-hash mismatch: {tag}')
        with np.load(out,allow_pickle=False) as z:
            keys=set(z.files)
            if keys!={'global_image_index','patch_index','image_embeddings'}: raise RuntimeError(f'array keys mismatch: {tag}')
            g=z['global_image_index']; p=z['patch_index']; x=z['image_embeddings']
            if x.shape!=(u['unique_crop_count'],512) or g.shape!=(len(x),) or p.shape!=(len(x),): raise RuntimeError(f'shape mismatch: {tag}')
            if not np.isfinite(x).all(): raise RuntimeError(f'nonfinite embedding: {tag}')
            maxnorm=float(np.max(np.abs(np.linalg.norm(x,axis=1)-1)))
            if maxnorm>2e-5: raise RuntimeError(f'embedding norm outside tolerance: {tag}: {maxnorm}')
            checks.append({'unit':tag,'sha256':got,'receipt_sha256':sha(recp),'rows':len(x),'max_norm_error':maxnorm})
    result={'schema':'Round24 image-only N1 crop embedding verification','manifest_sha256':msha,'units_verified':len(checks),'labels_opened':0,'test_features_opened':0,'mri_opened':0,'units':checks,'status':'PASS'}
    out=AUD/'N1_IMAGE_EMBEDDINGS_VERIFICATION.json'; out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    (AUD/'N1_IMAGE_EMBEDDINGS_VERIFICATION.sha256').write_text(sha(out)+'  '+out.name+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
