"""Compare existing native CT patient scores; reads no images or label files."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(values):
    a = np.asarray(values, dtype=float)*100
    return dict(mean=float(a.mean()), sample_sd=float(a.std(ddof=1)),
                min=float(a.min()), max=float(a.max()))


def main():
    p1_path = HERE/'output_retry1/per_patient.csv'
    v31_path = ROOT/'audit/round9/amended/PATIENT_RESULTS.json'
    p1 = {r['patient']:r for r in csv.DictReader(p1_path.open())
          if r['kind']=='refined' and r['scale']=='512'}
    v31 = {r['patient']:r for r in json.loads(v31_path.read_text())
           if (r['group'],r['arm'],r['kind'],r['scale'],r['organ']) ==
           ('CT_448','shift_s1_t0.4','F1','native','liver')}
    assert set(p1) == set(v31) and len(p1) == 20
    rows = []
    for patient in sorted(p1, key=int):
        a,b = p1[patient],v31[patient]
        assert int(a['slices']) == b['slices'], patient
        assert a['split'] == b['split'], patient
        assert int(a['tp'])+int(a['fn']) == b['tp']+b['fn'], patient
        rows.append(dict(patient=patient, split=a['split'], slices=int(a['slices']),
            p1_iou=float(a['liver_iou']), p1_dice=float(a['liver_dice']),
            v31_iou=b['iou'], v31_dice=b['dice'],
            difference_iou_pp=100*(b['iou']-float(a['liver_iou'])),
            difference_dice_pp=100*(b['dice']-float(a['liver_dice']))))
    output = dict(scope='native512, CT liver, patient-pooled scores; all20 development patients',
        labels_opened=0, input_files={str(p1_path):sha(p1_path),str(v31_path):sha(v31_path)},
        bootstrap=dict(patient_paired=True,resamples=10000,seed=20261015,confidence=0.99,
            interpretation='post-hoc descriptive development comparison; no multiplicity correction'),
        matched_patient_slice_and_ground_truth_foreground_counts=True, scopes={}, patients=rows)
    for scope,split in [('all20',None),('train16','train'),('val4','val')]:
        subset = rows if split is None else [r for r in rows if r['split']==split]
        item = dict(patients=len(subset),slices=sum(r['slices'] for r in subset), p1={},v31={},difference={})
        for metric in ('iou','dice'):
            a = np.array([r['p1_'+metric] for r in subset])
            b = np.array([r['v31_'+metric] for r in subset])
            item['p1'][metric],item['v31'][metric] = summary(a),summary(b)
            delta = 100*(b-a)
            rng = np.random.default_rng(20261015)
            bootstrap = delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
            low,high = map(float,np.percentile(bootstrap,[0.5,99.5]))
            item['difference'][metric] = dict(mean_pp=float(delta.mean()),ci99_pp=[low,high],
                v31_higher_patients=int((delta>0).sum()), p1_higher_patients=int((delta<0).sum()),
                ties=int((delta==0).sum()),includes_zero=low<=0<=high)
        output['scopes'][scope] = item
    with (HERE/'comparison_v31.json').open('x') as f:
        json.dump(output,f,indent=2);f.write('\n')
    with (HERE/'comparison_v31_patients.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    text = ['# Optimized P1 versus V3.1-shift (scale x1, threshold 0.4)', '',
        'Comparison of saved scores only; no new predictions, fitting or label-file reads. Both use the same 20 CT patients, slice counts and native ground-truth foreground counts. All numbers are development results.', '',
        '| Scope | P1 IoU mean ± SD % | V3.1 IoU mean ± SD % | V3.1 minus P1 pp [paired 99% CI] | P1 Dice % | V3.1 Dice % |',
        '|---|---|---|---|---|---|']
    for scope,item in output['scopes'].items():
        a,b,d=item['p1'],item['v31'],item['difference']['iou'];lo,hi=d['ci99_pp']
        text.append(f'| {scope} | {a["iou"]["mean"]:.4f} ± {a["iou"]["sample_sd"]:.4f} | '
            f'{b["iou"]["mean"]:.4f} ± {b["iou"]["sample_sd"]:.4f} | '
            f'{d["mean_pp"]:+.4f} [{lo:+.4f}, {hi:+.4f}] | '
            f'{a["dice"]["mean"]:.4f} | {b["dice"]["mean"]:.4f} |')
    text += ['', '## Per-patient native comparison', '',
        '| Patient | Split | Slices | P1 IoU % | V3.1 IoU % | V3.1 minus P1 pp |',
        '|---|---|---|---|---|---|']
    for r in rows:
        text.append(f'| {r["patient"]} | {r["split"]} | {r["slices"]} | '
            f'{100*r["p1_iou"]:.4f} | {100*r["v31_iou"]:.4f} | {r["difference_iou_pp"]:+.4f} |')
    text += ['', '## Interpretation limits', '',
        '- P1 uses a head trained on train16, plus train16 K-means and N2. V3.1 uses frozen V12 dense text maps with prompt ensembling and half-patch shifts, without head training or K-means.',
        '- Feature tap, naming mechanism, effective grid and refinement settings differ. This is not an isolated STEGO ablation.',
        '- V3.1 settings and earlier choices used these development patients; P1 all20 includes its training/fitting patients. Neither is an untouched test.',
        '- The paired 99% intervals resample patient differences 10,000 times using seed 20261015. They do not correct for historical selection, repeated experimentation or multiple comparisons.',
        '- Pooled IoU/Dice are comparable here. Mean-slice values are deliberately not contrasted: the old Round9 scorer uses empty/empty=1 per slice while src2 uses zero.',
        '- Producer: compare_v31.py. Input hashes, all patient rows, scope summaries and Dice intervals are in comparison_v31.json.']
    (HERE/'COMPARISON_V31.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(output['scopes'],indent=2))


if __name__ == '__main__':
    main()
