"""Read-only metadata/hash audit; never opens image or label arrays."""
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SCR = Path.home() / 'stego_scratch'

def read(path):
    if path.stat().st_flags & 0x40000000:
        raise RuntimeError('ONLINE_ONLY: ' + str(path))
    return json.loads(path.read_text())

def sha(path):
    if path.stat().st_flags & 0x40000000:
        raise RuntimeError('ONLINE_ONLY: ' + str(path))
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    ref = read(ROOT / 'audit/round17/ROI_EXTRACTION_MANIFEST.json')
    base = SCR / 'round18/v12_features'
    seal = read(base / 'MANIFEST.json')
    dev = (ROOT / 'audit/round15/DEVELOPMENT.txt').read_text().split()
    hashes = {}
    diffs = []
    full_diffs = []
    slices = 0
    for case in sorted(dev):
        p = base / (case + '.json')
        r = read(p)
        assert sha(p) == seal['receipts'][p.name], p
        q = SCR / 'round17/roi_features' / p.name
        assert sha(q) == ref['receipts'][p.name], q
        rr = read(q)
        whole = read(SCR / 'round16_v2/features_third' / p.name)
        assert r['z_indices'] == rr['z_indices'] == whole['z_indices']
        assert r['image_member_sha256'] == rr['image_sha256'] == whole['image_member_sha256']
        for z, a, b, c, d in zip(r['z_indices'], r['roi_box'], rr['rectangles'], r['whole_box'], whole['boxes']):
            slices += 1
            if a != b:
                diffs.append(dict(case=case, z=z, round18=a, frozen_round17=b))
            if c != d:
                full_diffs.append(dict(case=case, z=z, round18=c, frozen_round16=d))
        for frame in ['whole', 'roi']:
            rel = frame + '/' + case + '.npy'
            hashes[rel] = sha(base / rel)
            assert hashes[rel] == seal['files'][rel], rel
    result = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  cases=len(dev), slices=slices, feature_hashes_verified=len(hashes),
                  roi_mismatch_slices=len(diffs), roi_mismatch_cases=len({r['case'] for r in diffs}),
                  whole_mismatch_slices=len(full_diffs), roi_differences=diffs,
                  whole_differences=full_diffs, extraction_manifest_sha256=sha(base/'MANIFEST.json'),
                  declaration_sha256=sha(OUT/'DECLARED.md'), labels_opened=0,
                  image_arrays_opened=0, feature_arrays_decoded=0,
                  test_features_opened=0, mri_opened=0)
    p = OUT/'EXTRACTION_FIDELITY_AUDIT.json'
    p.write_text(json.dumps(result, indent=2)+'\n')
    (OUT/'EXTRACTION_FIDELITY_AUDIT.sha256').write_text(sha(p)+'  '+p.name+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['roi_differences','whole_differences']}, indent=2))

if __name__ == '__main__':
    main()
