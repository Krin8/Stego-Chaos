"""Independent post-run output-hash, label-order and patient-summary checks."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
OUT = HERE/'output_retry1'
ROOT = HERE.parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    final = json.loads((OUT/'final_manifest.json').read_text())
    for name, expected in final['outputs'].items():
        assert digest(OUT/name) == expected, name
    seal = json.loads((OUT/'prediction_manifest.json').read_text())
    a = json.loads((OUT/'stage_a_label_ledger.json').read_text())
    b = json.loads((OUT/'stage_b_label_ledger.json').read_text())
    assert a['labels_opened'] == []
    assert all(x['stage'] == 'B' and datetime.fromisoformat(x['time_utc']) >
               datetime.fromisoformat(seal['sealed_at_utc']) for x in b['label_opens'])
    for name, expected in seal['sources'].items():
        assert digest(ROOT/name) == expected, name
    rows = list(csv.DictReader((OUT/'per_patient.csv').open()))
    native = [r for r in rows if r['kind']=='refined' and r['scale']=='512']
    assert len(native) == 20 and sum(int(r['slices']) for r in native) == 2341
    metrics = json.loads((OUT/'metrics.json').read_text())
    results = {}
    for scope, split in [('all20',None),('train16','train'),('val4','val')]:
        selected = native if split is None else [r for r in native if r['split']==split]
        results[scope] = {}
        for metric in ('liver_iou','liver_dice'):
            values = [float(r[metric]) for r in selected]
            mean, std = statistics.mean(values), statistics.stdev(values)
            ref = metrics['results'][scope]['refined']['512']['patient_summary']['pooled'][metric]
            assert abs(mean-ref['mean']) < 1e-12 and abs(std-ref['std']) < 1e-12
            results[scope][metric] = dict(mean_percent=100*mean, sample_sd_percent=100*std)
    result = dict(passed=True, verified_output_files=len(final['outputs']),
        sources_unchanged=True, stage_a_label_opens=0, labels_after_seal=True,
        patients=20, slices=2341, independently_recomputed=results,
        final_manifest_sha256=digest(OUT/'final_manifest.json'))
    path = HERE/'independent_verification.json'
    with path.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
