"""Write input/output SHA-256 manifests for the P1 loss follow-up."""
from pathlib import Path
import hashlib,json,datetime
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
inputs={
 'audit/p1_loss_test_20261109/PROTOCOL.md':None,
 'audit/p1_loss_test_20261109/calibration.json':None,
 'audit/improve/B2_448_features.npy':'2542fe4a1a09af63b6d85ffdb9c6f9475b48203ecc0b98bfc9974ecd15ff2413',
 'audit/improve/metadata.json':None,
 'audit/improve/B2_448_extract.json':None,
 'audit/naming/image_records.json':None,
 'audit/naming/body_patch_geometry.npy':None,
 'audit/naming/stageA_manifest.json':None,
 'src2/configs/train_config.yaml':None,
 'src2/configs/pipeline.yaml':None,
 'src2/configs/chaos_splits_v2.json':None,
 'src2/modules.py':None,
 'src2/train_segmentation.py':None,
 'src2/reference_loss.py':None,
 'src2/correspondence.py':None,
 'src2/data.py':None,
 'src2/preprocessing.py':None,
 'src2/naming.py':None,
 'src2/clustering.py':None,
 'src2/postprocessing.py':None,
 'src2/utils.py':None,
 'audit/p1_clean_teacher/PROTOCOL.md':None,
 'audit/p1_clean_teacher/manifest.json':None,
 'audit/p1_clean_teacher/scores.json':None,
 'audit/p1_training_alignment/PROTOCOL.md':None,
 'audit/p1_training_alignment/predict_frozen/seal.json':None,
 'audit/p1_training_alignment/predict_control/seal.json':None,
 'audit/p1_clean_teacher/predict_clean/seal.json':None,
 'audit/round12/prototype_rerun/mask_integrity_opens.jsonl':None,
 'audit/round12/prototype_rerun/STAGE_B_INTEGRITY_PASS.json':None,
}
for p,expected in list(inputs.items()):
    actual=sha(ROOT/p)
    if expected and actual!=expected: raise SystemExit(f'Input hash mismatch: {p}: {actual}')
    inputs[p]=actual
(HERE/'inputs.json').write_text(json.dumps({'created_local':datetime.datetime.now().astimezone().isoformat(),
 'sha256':inputs},indent=2)+'\n')
outputs=[
 'PROTOCOL.md','calibration.json','experiment.py','experiment.log','commands.txt',
 'predict_preserve.py','predict_preserve_buggy_sealed.py','score_preserve.py',
 'score_hard_supplement.py','area_summary.py','finalize_manifest.py','inputs.json','REPORT.md',
 'preserve/final.pt','preserve/complete.json','preserve/train.jsonl',
 'preserve/resolved_config.json','preserve/initial.json','preserve/correspondence.json',
 'preserve/timing.json','preserve/process_snapshot.txt','predict_preserve/seal.json',
 'predict_preserve_v2/seal.json','predict_preserve_v2/centers.npy',
 'thresholds_before_holdout.json','thresholds_before_holdout.sha256','scores.json',
 'hard_metrics.json','patients.csv','score_reads.jsonl',
 'score_hard_supplement_reads.jsonl','area_summary.json'
]
out_hash={p:sha(HERE/p) for p in outputs}
manifest={'created_local':datetime.datetime.now().astimezone().isoformat(),
 'protocol_sha256':inputs['audit/p1_loss_test_20261109/PROTOCOL.md'],
 'feature_cache_sha256':inputs['audit/improve/B2_448_features.npy'],
 'inputs':inputs,'outputs':out_hash,
 'prediction_file_hashes_location':'predict_preserve_v2/seal.json (one SHA-256 per prediction file)',
 'superseded_unscored_seal_sha256':sha(HERE/'predict_preserve/seal.json'),
 'label_reads':{'training_and_stage_a':0,'primary_stage_b_mask_open_operations':1869,
 'supplementary_hard_metrics_mask_open_operations':1869,'unique_masks':1869,
 'patients_excluded':['5','6','8','30']}}
(HERE/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
(HERE/'MANIFEST.sha256').write_text(sha(HERE/'MANIFEST.json')+'  MANIFEST.json\n')
print((HERE/'MANIFEST.sha256').read_text(),end='')
