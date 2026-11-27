"""Score all sealed five-fold P1 OOF predictions; each native mask row is read once."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src2.metrics import counts, scores, aggregate
from src2.preprocessing import resize224

torch_threads = 2
try:
    import torch
    torch.set_num_threads(torch_threads)
except Exception:
    pass

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def loadj(path):
    return json.loads(Path(path).read_text())

# Confirm the already sealed, label-free stage before touching any mask values.
stage_path = OUT/'STAGE_A_SEAL.json'
stage_sha = sha(stage_path)
assert stage_sha == '0c954633d04c087750ede3a523f0225eae09bc3acab622dfc71f9a48d779fa00'
stage = loadj(stage_path)
assert stage['stage'] == 'A_sealed_before_mask_scoring' and stage['labels_read'] == 0
assert stage['expected_samples'] == stage['covered_samples'] == stage['unique_heldout_samples'] == 2341
assert stage['protocol_sha256'] == sha(OUT/'PROTOCOL.md')
assert stage['all_prediction_hashes_verified'] is True
for fold in range(1, 6):
    fs = stage['fold_seals'][str(fold)]
    for rel, expected in fs['outputs'].items():
        assert sha(ROOT/rel) == expected, f'Stage-A prediction changed: {rel}'
    assert sha(ROOT/fs['seal_path']) == fs['seal_sha256']

metadata = loadj(ROOT/'audit/improve/metadata.json')
records = metadata['records']
records_by_id = {r['sample_id']:r for r in records}
assert len(records) == len(records_by_id) == 2341
image_records = loadj(ROOT/'audit/naming/image_records.json')
assert [r['sample_id'] for r in records] == [r['sample_id'] for r in image_records]

pred_by_id = {}
pred_arrays = {}
fold_by_id = {}
for fold in range(1, 6):
    d = OUT/f'fold{fold}'/'predictions'
    manifest = loadj(d/'prediction_manifest.json')
    assert manifest['fold'] == fold and manifest['labels_read'] is False
    a = np.load(d/'N2_refined.npy', mmap_mode='r', allow_pickle=False)
    assert a.shape == (len(manifest['sample_ids']), 512, 512) and a.dtype == np.uint8
    pred_arrays[fold] = a
    for j, sid in enumerate(manifest['sample_ids']):
        assert sid not in pred_by_id
        pred_by_id[sid] = j
        fold_by_id[sid] = fold
assert set(pred_by_id) == set(records_by_id)

mask_path = ROOT/'audit/improve/scoring_masks_native.npy'
st = os.stat(mask_path)  # stat only; do not read annotation values before this point.
assert st.st_size == 613679232
labels = np.load(mask_path, mmap_mode='r', allow_pickle=False)
assert labels.shape == (2341, 512, 512) and labels.dtype == np.uint8
row_bytes = 512*512
data_offset = labels.offset
assert data_offset > 0

# Existing manifest recorded this digest. Hash it as the same row bytes are read
# once, in metadata order, for scoring; do not make a separate full-file pass.
prior_mask_sha = '6867155f8867ab8410f5e21ab7b3313cbfef9a2e285d7be15c6dc67b797de75c'
file_hasher = hashlib.sha256()
with open(mask_path, 'rb') as f:
    header = f.read(data_offset)
assert len(header) == data_offset
file_hasher.update(header)

reads_path = OUT/'score_reads.jsonl'
rows = []
with open(reads_path, 'w') as ledger:
    for i, r in enumerate(records):
        sid = r['sample_id']; patient = str(r['patient']); fold = fold_by_id[sid]
        y_raw = labels[i]
        y_bytes = y_raw.tobytes(order='C')
        file_hasher.update(y_bytes)
        y_hash = hashlib.sha256(y_bytes).hexdigest()
        ledger.write(json.dumps({'row':i,'sample_id':sid,'patient':patient,'fold':fold,
            'path':'audit/improve/scoring_masks_native.npy','offset':data_offset+i*row_bytes,
            'bytes':row_bytes,'row_sha256':y_hash,'purpose':'score sealed held-out prediction'})+'\n')
        y = (y_raw == 1)
        j = pred_by_id[sid]
        p_native = np.asarray(pred_arrays[fold][j]) != 0
        assert p_native.shape == y.shape
        native = scores(counts(p_native, y))
        p224 = resize224(p_native)
        y224 = resize224(y)
        at224 = scores(counts(p224, y224))
        rows.append({'index':i,'sample_id':sid,'patient':patient,'fold':fold,
                     'native':native,'224':at224})

actual_mask_sha = file_hasher.hexdigest()
if actual_mask_sha != prior_mask_sha:
    raise RuntimeError(f'Native scoring mask differs from prior recorded digest: {actual_mask_sha} != {prior_mask_sha}; scores withheld')

result = {}
for scale in ('native','224'):
    metric_rows = []
    for r in rows:
        metric_rows.append({'index':r['index'],'sample_id':r['sample_id'],'patient':r['patient'],**r[scale]})
    overall = aggregate(metric_rows)
    per_fold = {}
    for fold in range(1, 6):
        per_fold[str(fold)] = aggregate([r for r in metric_rows if r['index'] in {
            i for i,sid in enumerate([x['sample_id'] for x in records]) if fold_by_id[sid] == fold
        }])
    result[scale] = {'all_patients':overall,'per_fold':per_fold}

provenance = {
    'protocol_sha256':stage['protocol_sha256'],
    'stage_a_seal_sha256':stage_sha,
    'stage_a_labels_opened':0,
    'stage_b_mask_path':'audit/improve/scoring_masks_native.npy',
    'stage_b_mask_sha256':actual_mask_sha,
    'prior_manifest_mask_sha256':prior_mask_sha,
    'mask_hash_matches_prior_manifest':True,
    'labels_read':len(rows),
    'unique_sample_rows':len({r['sample_id'] for r in rows}),
    'patient_count':len({r['patient'] for r in rows}),
    'label_use':'scoring sealed OOF N2 hard and refined predictions only',
    'row_ledger':'score_reads.jsonl',
    'metrics':result,
}
(OUT/'metrics.json').write_text(json.dumps(provenance, indent=2)+'\n')
print(json.dumps({k:{'mean':v['all_patients']['patient_summary']['pooled'],
                     'global_pooled':v['all_patients']['globally_pooled'],
                     'per_patient':v['all_patients']['patients']} for k,v in result.items()}, indent=2))
print('mask_sha256',actual_mask_sha,'rows',len(rows))
