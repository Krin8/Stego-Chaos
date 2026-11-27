"""Verify the five sealed image-only folds and write the global Stage-A seal."""
from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text())

protocol_sha = sha(OUT/'PROTOCOL.md')
expected_protocol = (OUT/'PROTOCOL.sha256').read_text().split()[0]
assert protocol_sha == expected_protocol
assert (OUT/'PROTOCOL.sha256').read_text().split()[0] == protocol_sha
prepared = read_json(OUT/'PREPARED.json')
assert prepared['protocol_sha256'] == protocol_sha
prepared_sha = sha(OUT/'PREPARED.json')

verified_inputs = {}
for rel, expected in prepared['inputs'].items():
    path = ROOT/rel
    actual = sha(path)
    assert actual == expected, f'prepared input hash mismatch: {rel}'
    verified_inputs[rel] = actual
verified_prepared = {}
for rel, expected in prepared['prepared_files'].items():
    path = ROOT/rel
    actual = sha(path)
    assert actual == expected, f'prepared file hash mismatch: {rel}'
    verified_prepared[rel] = actual

metadata = read_json(ROOT/'audit/improve/metadata.json')
records = metadata['records']
sample_ids = [r['sample_id'] for r in records]
assert len(sample_ids) == 2341 and len(set(sample_ids)) == len(sample_ids)
ids_sha = hashlib.sha256(json.dumps(sample_ids, separators=(',', ':')).encode()).hexdigest()
assert ids_sha == metadata['ordered_ids_sha256']
sample_to_row = {s:i for i,s in enumerate(sample_ids)}

all_heldout = []
fold_seals = {}
prediction_files = {}
fold_summaries = []
for fold in range(1, 6):
    d = OUT/f'fold{fold}'
    seal_path = d/'STAGE_A_SEAL.json'
    manifest_path = d/'predictions/prediction_manifest.json'
    assert seal_path.is_file() and manifest_path.is_file()
    seal = read_json(seal_path)
    manifest = read_json(manifest_path)
    assert seal['protocol_sha256'] == protocol_sha
    assert seal['labels_read'] is False and manifest['labels_read'] is False
    complete = read_json(d/'training/complete.json')
    ckpt_sha = sha(d/'training/final.pt')
    assert ckpt_sha == complete['checkpoint_sha256'] == seal['checkpoint_sha256'] == manifest['checkpoint_sha256']
    assert len(complete['monitors']) > 0 and all(m.get('healthy', False) for m in complete['monitors'])
    fit_sha = sha(d/'fit/fit.json')
    assert fit_sha == seal['fit_sha256'] == manifest['fit_sha256']
    assert manifest['fold'] == fold and manifest['test_patients'] == read_json(d/'patients.json')['test']
    assert set(manifest['train_patients']).isdisjoint(manifest['test_patients'])
    assert len(manifest['sample_ids']) == len(manifest['indices']) == len(set(manifest['sample_ids']))
    assert len(manifest['sample_ids']) == len(manifest['test_patients'] and [r for r in records if r['patient'] in manifest['test_patients']])
    assert all(records[sample_to_row[s]]['patient'] in manifest['test_patients'] for s in manifest['sample_ids'])
    all_heldout.extend(manifest['sample_ids'])
    outputs = {}
    for name, expected in manifest['outputs'].items():
        path = d/'predictions'/name
        actual = sha(path)
        assert actual == expected == seal['prediction_outputs'][name], f'prediction hash mismatch: fold {fold} {name}'
        outputs[str(path.relative_to(ROOT))] = actual
    assert seal['prediction_manifest_sha256'] == sha(manifest_path)
    assert seal['protocol_sha256'] == protocol_sha
    fold_seals[str(fold)] = {'seal_path':str(seal_path.relative_to(ROOT)), 'seal_sha256':sha(seal_path), 'checkpoint_sha256':ckpt_sha, 'fit_sha256':fit_sha, 'prediction_manifest_sha256':sha(manifest_path), 'outputs':outputs}
    fold_summaries.append({'fold':fold,'train_images':read_json(d/'fit/fit.json')['train_samples'],'heldout_images':len(manifest['sample_ids']),'heldout_patients':manifest['test_patients'],'n2_cluster':manifest['selected_cluster'],'threshold':manifest['threshold']})

assert len(all_heldout) == 2341 and len(set(all_heldout)) == 2341
assert set(all_heldout) == set(sample_ids)

code_files = [
    'src2/train_segmentation.py','src2/loss.py','src2/modules.py','src2/data.py',
    'src2/fit_clusters.py','src2/clustering.py','src2/preprocessing.py',
    'src2/postprocessing.py','src2/metrics.py',
    'audit/p1_clean_teacher_oof_20261110/prepare.py','audit/p1_clean_teacher_oof_20261110/run_fold_a.py',
    'audit/p1_clean_teacher_oof_20261110/verify_and_seal.py',
]
code_hashes = {rel:sha(ROOT/rel) for rel in code_files}
global_seal = {
    'stage':'A_sealed_before_mask_scoring', 'protocol_sha256':protocol_sha,
    'prepared_manifest_sha256':prepared_sha, 'ordered_sample_id_sha256':ids_sha,
    'expected_samples':2341,'covered_samples':len(all_heldout),'unique_heldout_samples':len(set(all_heldout)),
    'labels_read':0,'all_prediction_hashes_verified':True,
    'verified_prepared_inputs':verified_inputs,'verified_prepared_files':verified_prepared,
    'code_hashes':code_hashes,'folds':fold_summaries,'fold_seals':fold_seals,
}
path = OUT/'STAGE_A_SEAL.json'
path.write_text(json.dumps(global_seal, indent=2)+'\n')
global_seal['global_seal_sha256'] = sha(path)
print(json.dumps(global_seal, indent=2))
