"""Approved one-pass CT-only Stage B; no inference or MRI label access."""
import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
import nibabel as nib
import numpy as np
from scorers import counts_canonical, counts_native, metrics_a, metrics_b, liver_range, summarize

OUT = Path(__file__).resolve().parent
ROUND = OUT.parent
ROOT = ROUND.parent.parent
PRED = ROUND / 'external_single_run'
ARCHIVE = ROOT / 'external_data/amos22/amos22.zip'
ARMS = ['A1', 'A2', 'A3', 'A4', 'A5']
sys.path.insert(0, str(ROUND))
from geometry import affine_rule, to_canonical


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def event(data):
    with (OUT / 'label_access.jsonl').open('a') as f:
        f.write(json.dumps(dict(timestamp=now(), **data), allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def local(path):
    st = path.stat()
    if getattr(st, 'st_flags', 0) & 0x40000000:
        raise RuntimeError('Online-only input: ' + str(path))
    return st


def preflight():
    auth = json.loads((OUT / 'AUTHORIZATION.json').read_text())
    seal = json.loads((PRED / 'STAGE_A_SEAL.json').read_text())
    bindings = {
        PRED/'STAGE_A_SEAL.json': auth['stage_a_seal_sha256'],
        ROUND/'DECLARED_EXTERNAL.md': auth['declaration_sha256'],
        ROUND/'FROZEN_EXTERNAL.md': auth['freeze_sha256'],
        OUT/'DECLARED_AMENDMENT.md': auth['amendment_sha256'],
        ROUND/'EXTERNAL_CASE_LOCK.json': seal['case_lock_sha256'],
        ROUND/'EXTERNAL_RUN_AUTHORIZATION.json': seal['authorization_sha256'],
        ROUND/'MANIFEST.json': seal['readiness_manifest_sha256'],
    }
    for path, expected in bindings.items():
        local(path)
        if sha(path) != expected:
            raise RuntimeError('Declaration/seal mismatch: ' + str(path))
    for name, expected in seal['source_sha256'].items():
        if sha(ROUND/name) != expected:
            raise RuntimeError('Stage A source mismatch: ' + name)
    tests = json.loads((OUT/'SYNTHETIC_TESTS.json').read_text())
    assert tests['passed'] and tests['count'] == 63 and tests['external_label_opens'] == 0
    integration = json.loads((OUT/'synthetic_io/RESULT.json').read_text())
    assert integration['passed'] and integration['external_label_opens'] == 0
    def verify(item):
        name, expected = item
        path = PRED/name
        local(path)
        if sha(path) != expected:
            raise RuntimeError('Sealed output mismatch: ' + name)
        return True
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        verified = sum(pool.map(verify, seal['files'].items()))
    records = json.loads((PRED/'records.json').read_text())
    ct = {r['case_id']: r for r in records if r['route'] == 'CT'}
    lock = json.loads((ROUND/'EXTERNAL_CASE_LOCK.json').read_text())
    assert len(ct) == 40 and set(ct) == set(auth['ct_cases'])
    assert auth['ct_cases'] == lock['selected_ct_cases']
    for record in ct.values():
        for z in range(record['slices']):
            for arm in ARMS:
                assert f"{record['attempt']}/{z:04d}_{arm}.npz" in seal['files']
    ledger = json.loads((PRED/'LABEL_USE_LEDGER.json').read_text())
    assert all(ledger[k] == 0 for k in ['external_label_opens','external_label_decodes','external_label_hashes'])
    doc = json.loads((OUT/'DATASET_DOCUMENTATION.json').read_text())
    # This is dataset documentation, never a voxel label file.
    doc_path = ROOT/'external_data/amos22/extracted/amos22/dataset.json'
    doc_digest = sha(doc_path)
    assert doc_digest in json.dumps(doc), 'Dataset documentation identity changed'
    dataset = json.loads(doc_path.read_text())
    assert dataset['labels']['6'].lower() == 'liver'
    archive_stat = local(ARCHIVE)
    members = {}
    for case in auth['ct_cases']:
        m = ct[case]['image_receipt']['member']
        assert '/imagesTr/' in m or '/imagesVa/' in m
        m = m.replace('/imagesTr/', '/labelsTr/').replace('/imagesVa/', '/labelsVa/')
        assert int(case.split('_')[1]) < 500
        members[case] = m
    # ZIP directory metadata only; no member is opened in preflight.
    with zipfile.ZipFile(ARCHIVE, 'r') as archive:
        member_meta = {}
        for case, m in members.items():
            info = archive.getinfo(m)
            member_meta[case] = dict(member=m, size=info.file_size, crc32=f'{info.CRC:08x}')
    result = dict(status='PASS', timestamp=now(), stage_a_seal_sha256=sha(PRED/'STAGE_A_SEAL.json'),
                  files_verified=verified, seconds=time.perf_counter()-started,
                  bindings={str(p.relative_to(ROOT)):h for p,h in bindings.items()},
                  CT_cases=40, CT_slices=sum(r['slices'] for r in ct.values()),
                  MRI_stage_b='deferred by user', external_label_opens=0,
                  archive_path=str(ARCHIVE), archive_bytes=archive_stat.st_size,
                  archive_content_rehashed=False, label_member_metadata_only=member_meta,
                  dataset_documentation_sha256=doc_digest)
    write_json(OUT/'PREFLIGHT.json', result)
    names = ['run_ct.py','scorers.py','test_scorers.py','SYNTHETIC_TESTS.json',
             'AUTHORIZATION.json','DECLARED_AMENDMENT.md','DATASET_DOCUMENTATION.json','PREFLIGHT.json',
             'test_io_guard.py','synthetic_io/RESULT.json']
    write_json(OUT/'SCORER_SOURCE_SEAL.json', dict(timestamp=now(), before_any_label_open=True,
        files={name:sha(OUT/name) for name in names}, geometry_sha256=sha(ROUND/'geometry.py'),
        numpy=np.__version__, nibabel=nib.__version__, python=sys.version))
    print('PREFLIGHT PASS:', verified, 'hashes; CT label opens 0; MRI label opens 0', flush=True)
    return auth, seal, ct, members, dataset


def install_guard(members):
    allowed = set(members.values())
    accesses = {}
    original_open = zipfile.ZipFile.open
    def member_open(self, name, mode='r', *args, **kwargs):
        filename = self.filename
        is_archive = isinstance(filename, (str, os.PathLike)) and Path(filename).resolve() == ARCHIVE.resolve()
        if is_archive:
            member = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
            if mode != 'r' or member not in allowed or accesses.get(member,0):
                raise RuntimeError('Disallowed/repeated label member access: ' + member)
            case = next(c for c,m in members.items() if m == member)
            event(dict(action='label_member_open', case_id=case, modality='CT', member=member,
                       purpose='native liver scoring only; two scorers share one decode',
                       open_number=1, MRI_label_opens=0))
            accesses[member] = 1
        return original_open(self, name, mode, *args, **kwargs)
    zipfile.ZipFile.open = member_open
    def audit(name, args):
        if name in ('socket.connect','socket.getaddrinfo'):
            raise RuntimeError('Network disabled in CT Stage B')
        if name == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).absolute()
            if any(part in ('labelsTr','labelsVa','labelsTs') for part in path.parts):
                raise RuntimeError('Direct label-file access forbidden; one locked CT ZIP member only')
            mode = args[1] or ''
            flags = args[2] or 0
            writing = any(x in mode for x in 'wax+') or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)
            if writing and not path.is_relative_to(OUT) and str(path) != '/dev/null':
                raise RuntimeError('Write outside CT Stage B directory: ' + str(path))
    sys.addaudithook(audit)
    return accesses


def decode_label_once(archive, case, member, record, ids):
    data = archive.read(member)  # guarded: exactly one ZIP-member open
    digest = hashlib.sha256(data).hexdigest()
    decoded = gzip.decompress(data)
    img = nib.Nifti1Image.from_bytes(decoded)
    labels = np.asanyarray(img.dataobj)  # the only voxel materialization
    if not np.isfinite(labels).all() or not np.equal(labels,np.rint(labels)).all():
        raise RuntimeError('Noninteger/nonfinite label values: ' + case)
    values, counts = np.unique(labels,return_counts=True)
    if not set(map(int,values)).issubset(ids):
        raise RuntimeError('Undocumented label ID: ' + case)
    slope = float(getattr(img.dataobj,'slope',1))
    intercept = float(getattr(img.dataobj,'inter',0))
    if slope != 1 or intercept != 0:
        raise RuntimeError('Unsupported label scaling: ' + case)
    s,sc = img.get_sform(coded=True)
    q,qc = img.get_qform(coded=True)
    if not sc and not qc:
        raise RuntimeError('Missing coded label affine: ' + case)
    if sc and qc and not np.allclose(s,q,rtol=0,atol=1e-4):
        raise RuntimeError('Conflicting label affines: ' + case)
    affine = s if sc else q
    if list(labels.shape) != record['geometry']['shape'] or not np.allclose(affine,record['geometry']['affine_ras'],rtol=0,atol=1e-4):
        raise RuntimeError('Image/label geometry mismatch: ' + case)
    if img.header.get_xyzt_units()[0] != 'mm':
        raise RuntimeError('Unsupported label affine units: ' + case)
    rule = affine_rule(affine,labels.shape)
    assert rule['perm'] == record['geometry']['perm'] and rule['flip'] == record['geometry']['flip']
    receipt = dict(action='label_decoded',case_id=case,modality='CT',member=member,
        sha256=digest,compressed_bytes=len(data),uncompressed_bytes=len(decoded),
        shape=list(labels.shape),affine_ras=affine.tolist(),slope=slope,intercept=intercept,
        label_pixels={str(int(v)):int(n) for v,n in zip(values,counts)},
        decode_count=1,shared_between_scorers=True,MRI_label_opens=0)
    event(receipt)
    write_json(OUT/'label_receipts'/f'{case}.json',receipt)
    return labels,rule


def load_prediction(record, arm, seal):
    stack = np.empty((record['slices'],512,512),bool)
    for z in range(record['slices']):
        name = f"{record['attempt']}/{z:04d}_{arm}.npz"
        data = (PRED/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != seal['files'][name]:
            raise RuntimeError('Prediction changed since seal: '+name)
        with np.load(io.BytesIO(data),allow_pickle=False) as values:
            shape = tuple(values['shape'])
            bits = values['bits']
            assert shape == (1,512,512) and bits.shape == (1,512,64) and bits.dtype == np.uint8
            stack[z] = np.unpackbits(bits,axis=-1,count=512)[0].astype(bool)
    return stack


def score():
    # Never silently reopen labels after an interrupted attempt.
    if (OUT/'label_access.jsonl').exists() or (OUT/'SCORING_STARTED.json').exists():
        raise RuntimeError('Prior label-access/scoring state exists; automatic rerun forbidden')
    auth, seal, ct, members, dataset = preflight()
    for name in ('cases','label_receipts'):
        (OUT/name).mkdir(exist_ok=False)
    write_json(OUT/'SCORING_STARTED.json', dict(timestamp=now(), CT_labels_authorized=40,
        MRI_stage_b='deferred by user', MRI_labels_authorized=0,
        scorer_source_seal_sha256=sha(OUT/'SCORER_SOURCE_SEAL.json')))
    accesses = install_guard(members)
    ids = set(map(int,dataset['labels']))
    all_cases = []
    with zipfile.ZipFile(ARCHIVE,'r') as archive:
        for index,case in enumerate(auth['ct_cases']):
            record = ct[case]
            labels,rule = decode_label_once(archive,case,members[case],record,ids)
            target = to_canonical(labels,rule) == 6
            assert target.shape == (record['slices'],512,512)
            truth_sizes = target.sum(axis=(1,2)).astype(np.int64)
            result = dict(case_id=case,slices=record['slices'],native_shape=list(labels.shape),
                          liver_pixels=int(truth_sizes.sum()),empty_gt_slices=int((truth_sizes==0).sum()),arms={})
            for arm in ARMS:
                prediction = load_prediction(record,arm,seal)
                a = counts_canonical(prediction,target)
                b = counts_native(prediction,labels,rule['affine_ras'],6)
                if not np.array_equal(a,b):
                    raise RuntimeError('Independent scorer disagreement: '+case+'/'+arm)
                primary = metrics_a(a)
                assert primary == metrics_b(b)
                extent = liver_range(a)
                secondary = None if extent is None else metrics_a(a[slice(*extent)])
                assert secondary is None or secondary == metrics_b(b[slice(*extent)])
                empty = truth_sizes == 0
                result['arms'][arm] = dict(primary=primary,secondary=secondary,secondary_z_range=extent,
                    counts=a.tolist(),independent_scorer_max_count_difference=0,
                    empty_gt_fp_pixels=int(a[empty,1].sum()),
                    empty_gt_slices_with_fp=int((a[empty,1]>0).sum()),
                    predicted_pixels=int(a[:,0].sum()+a[:,1].sum()),
                    mean_slice_iou=float(np.mean([metrics_a(c[None,:])['iou'] for c in a])),
                    mean_slice_dice=float(np.mean([metrics_a(c[None,:])['dice'] for c in a])))
                del prediction
            write_json(OUT/'cases'/f'{case}.json',result)
            all_cases.append(result)
            print(f'CT scored {index+1}/40: {case}; independent counts agree; label opened once',flush=True)
            del target,labels
    assert len(accesses) == 40 and all(v == 1 for v in accesses.values())
    write_json(OUT/'LABEL_USE_LEDGER.json', dict(timestamp=now(),Stage_A_external_label_opens=0,
        Stage_B_CT_label_opens=40,Stage_B_CT_label_decodes=40,Stage_B_CT_label_hashes=40,
        MRI_stage_b='deferred by user',MRI_external_label_opens=0,MRI_external_label_decodes=0,
        MRI_external_label_hashes=0,MRI_predictions='sealed and unscored; unchanged',
        purpose='CT scoring only, no fitting, parameter changes, or selection',
        case_members=members,events='label_access.jsonl',independent_scorers_share_one_decoding=True))
    summarize_cases(all_cases,auth)


def summarize_cases(cases,auth):
    rng = np.random.default_rng(auth['bootstrap_seed'])
    indices = rng.integers(0,len(cases),size=(auth['bootstrap_resamples'],len(cases)))
    summary = dict(timestamp=now(),case_count=len(cases),slices=sum(c['slices'] for c in cases),
        units='fraction; multiply by 100 for percentage points',native_frame='512x512',
        bootstrap_seed=auth['bootstrap_seed'],bootstrap_resamples=auth['bootstrap_resamples'],
        patient_weighting='equal patients after pixel pooling within patient',
        empty_gt_slices=sum(c['empty_gt_slices'] for c in cases),
        absent_liver_cases=[c['case_id'] for c in cases if c['liver_pixels']==0],
        arms={},paired={})
    rows=[]
    slice_rows=[]
    for arm in ARMS:
        entry={}
        for scope in ('primary','secondary'):
            eligible = [c for c in cases if c['arms'][arm][scope] is not None]
            idx = indices if len(eligible)==len(cases) else np.random.default_rng(auth['bootstrap_seed']).integers(0,len(eligible),size=(auth['bootstrap_resamples'],len(eligible)))
            entry[scope]={m:summarize([c['arms'][arm][scope][m] for c in eligible],idx) for m in ('iou','dice')} if eligible else None
        fp=sum(c['arms'][arm]['empty_gt_fp_pixels'] for c in cases)
        entry['empty_gt_fp_pixels']=fp
        entry['empty_gt_slices_with_fp']=sum(c['arms'][arm]['empty_gt_slices_with_fp'] for c in cases)
        entry['mean_fp_pixels_per_empty_gt_slice']=fp/summary['empty_gt_slices'] if summary['empty_gt_slices'] else None
        entry['empty_predicted_cases']=[c['case_id'] for c in cases if c['arms'][arm]['predicted_pixels']==0]
        summary['arms'][arm]=entry
        for c in cases:
            a=c['arms'][arm]
            row=dict(case_id=c['case_id'],arm=arm,slices=c['slices'],liver_pixels=c['liver_pixels'],
                     empty_gt_slices=c['empty_gt_slices'],empty_gt_fp_pixels=a['empty_gt_fp_pixels'],
                     empty_gt_slices_with_fp=a['empty_gt_slices_with_fp'],predicted_pixels=a['predicted_pixels'],
                     mean_slice_iou=a['mean_slice_iou'],mean_slice_dice=a['mean_slice_dice'])
            for scope in ('primary','secondary'):
                for metric in ('iou','dice'):
                    row[scope+'_'+metric]=None if a[scope] is None else a[scope][metric]
            rows.append(row)
            for z,count in enumerate(a['counts']):
                slice_rows.append(dict(case_id=c['case_id'],arm=arm,z=z,tp=count[0],fp=count[1],fn=count[2],tn=count[3],**metrics_a(np.asarray(count)[None,:])))
    for first,second in [('A1','A5'),('A2','A5')]:
        name=first+' minus '+second
        summary['paired'][name]={}
        for scope in ('primary','secondary'):
            eligible=[c for c in cases if c['arms'][first][scope] is not None and c['arms'][second][scope] is not None]
            idx=indices if len(eligible)==len(cases) else np.random.default_rng(auth['bootstrap_seed']).integers(0,len(eligible),size=(auth['bootstrap_resamples'],len(eligible)))
            summary['paired'][name][scope]={metric:summarize([c['arms'][first][scope][metric]-c['arms'][second][scope][metric] for c in eligible],idx) for metric in ('iou','dice')} if eligible else None
    for name,values in [('per_patient.csv',rows),('per_slice.csv',slice_rows)]:
        with (OUT/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    write_json(OUT/'SUMMARY.json',summary)
    write_json(OUT/'SCORING_COMPLETE.json',dict(timestamp=now(),CT_volumes=40,
        CT_label_opens=40,MRI_label_opens=0,independent_scorer_agreement='exact on every slice/arm',
        slices=summary['slices'],scored_slice_arm_pairs=len(slice_rows)))
    print('CT STAGE B COMPLETE. MRI deferred; labels opened 0.',flush=True)


if __name__=='__main__':
    try:
        score()
    except Exception as exc:
        error=dict(timestamp=now(),error=str(exc),traceback=traceback.format_exc(),
                   policy='STOP; preserve partial outputs; no automatic label reopening')
        path=OUT/('STOPPED_'+dt.datetime.now().strftime('%Y%m%dT%H%M%S')+'.json')
        write_json(path,error)
        raise
