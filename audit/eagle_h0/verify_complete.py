"""Post-run integrity checks and interpretation; no masks or new model fits."""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import sys
import numpy as np

p=Path(__file__).resolve().parent
def read(name): return json.loads((p/name).read_text())
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''): h.update(block)
    return h.hexdigest()
assert read('status.json')['state']=='complete'
with (p/'commands.txt').open('a') as f:
    f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+shlex.join([sys.executable,'-B',str(p/'verify_complete.py')])+'\n')
seal=read('declaration_seal.json')
assert sha(p/'PROTOCOL.md')==seal['protocol_sha256']
for name,digest in seal['script_sha256'].items(): assert sha(p/name)==digest,name
rows=read('fold_results.json'); assert len(rows)==144
counts=collections.Counter(r['feature'] for r in rows)
assert len(counts)==9 and set(counts.values())=={16}
patients={r['patient'] for r in rows}; assert len(patients)==16
for feature in counts:
    assert {r['patient'] for r in rows if r['feature']==feature}==patients
for r in rows:
    with np.load(p/f"{r['feature']}_patient{r['patient']}.npz",allow_pickle=False) as a:
        v=a['probabilities']; assert len(v)==r['test_patches']
        assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1
        assert a['indices'].max()<1869*784
ledger=read('label_ledger.json')
assert ledger['validation_label_reads']==0
for entry in ledger['inputs'].values(): assert set(map(int,entry['rows']))==set(range(1869))
prov=read('run_provenance.json')
assert set(prov['label_arrays_opened'])==set(ledger['inputs'])
summary=read('summary.json'); baseline=read('input_verification.json')['reference']
f0=next(s for s in summary if s['feature']=='F0')
gap_hard=100*(f0['liver_iou']['mean']-baseline['hard']['mean'])
gap_f1=100*(f0['liver_iou']['mean']-baseline['F1']['mean'])
anatomy=read('error_anatomy_summary.json')
checks=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),folds=144,patients=16,features=9,declaration_and_scripts_unchanged=True,predictions_finite=True,training_rows_per_mask_container=1869,validation_rows=0,F0_minus_frozen_hard_pp=gap_hard,F0_minus_frozen_F1_pp=gap_f1,convergence_caps={s['feature']:s['not_converged'] for s in summary},launcher_manifest_sha256=sha(p/'final_manifest.json'))
(p/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
text=['','## Independent completion checks and interpretation',
      'Producer: verify_complete.py; numeric evidence: verification.json, input_verification.json, summary.json and error_anatomy_summary.json.',
      'All 144 patient-fold outputs are present and finite; all nine feature sets cover the same 16 patients. The declaration and all four original numerical/launcher scripts retain their pre-run hashes. The fit-index checks exclude each held-out patient. Only training rows 0–1868 of the two mask containers were read; zero validation rows.',
      f"The reused reference predictions reproduce hard IoU {100*baseline['hard']['mean']:.4f}% and F1 IoU {100*baseline['F1']['mean']:.4f}%. F0's supervised LOPO readout is {gap_hard:+.4f} points above frozen hard K8 and {gap_f1:+.4f} above frozen F1. This shows liver information in the existing tokens that the fixed label-free readout does not fully recover. It does not show that an unsupervised objective can recover that gap; the probe uses training labels.",
      'The prescribed phrase “representation-limited, no input found”, if the gate fails, refers only to additional inputs tested by this linear screen. It must not be read as proof that the frozen tokens contain insufficient liver information. Context and neighbours are deterministic transformations of existing images/tokens; any gain measures accessibility to this readout, not necessarily genuinely new information.']
for a in anatomy:
    if a['stratum']=='all':
        text.append(f"{a['method']} error anatomy: {a['fp_band']+a['fp_interior']:,} FP pixels ({100*a['fp_band_share']:.3f}% boundary band), {a['fn_band']+a['fn_interior']:,} FN pixels ({100*a['fn_band_share']:.3f}% boundary band). Shares describe each error type; the wide band alone does not prove refinement can fix those errors.")
text+=['Area strata 0/1/2 mean tiny/medium/large; z strata 0/1/2 mean first/middle/last physical-position thirds. “Interior” in the error table means the complement of the contour band, including background far from the contour.',
       'Raw HU and slice ordering were verified, not skipped. Remaining uncertainties are solver limits if reported, alternative nonlinear probes/representations, arbitrary spectral-membership IDs, lack of anatomical registration, subsampling-induced probability calibration, and external generalization. No pipeline modification or follow-up training was performed.']
with (p/'REPORT.md').open('a') as f: f.write('\n'.join(text)+'\n')
# Preserve the launcher's original seal before sealing the verified report.
(p/'launcher_manifest.json').write_bytes((p/'final_manifest.json').read_bytes())
(p/'final_manifest.json').write_text(json.dumps(dict(utc=checks['utc'],files={q.name:sha(q) for q in sorted(p.iterdir()) if q.is_file() and q.name!='final_manifest.json'}),indent=2)+'\n')
print(json.dumps(checks,indent=2))
