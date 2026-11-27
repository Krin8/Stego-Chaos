"""Stage B: fit-only threshold choice, then one-pass internal holdout scoring."""
from pathlib import Path
import json, hashlib, csv
import sys
import numpy as np
from PIL import Image
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from src2.utils import sha256, write_json
from src2.preprocessing import resize224
ARMS = ['frozen', 'control', 'clean', 'feature_keep']
TAUS = [.50, .40, .30, .25, .20, .15]

def load_bits(path, key):
    with np.load(path, allow_pickle=False) as z:
        packed = z[key]
    return np.unpackbits(packed, axis=-1, count=512).astype(bool)

def triplet(pred, truth):
    tp = int(np.count_nonzero(pred & truth))
    return np.array([tp, int(np.count_nonzero(pred))-tp,
                     int(np.count_nonzero(truth))-tp], np.int64)

def percentages(counts):
    tp, fp, fn = np.moveaxis(np.asarray(counts, np.float64), -1, 0)
    iou = np.divide(tp, tp+fp+fn, out=np.zeros_like(tp), where=(tp+fp+fn)>0)*100
    dice = np.divide(2*tp, 2*tp+fp+fn, out=np.zeros_like(tp), where=(2*tp+fp+fn)>0)*100
    return np.stack([iou, dice], axis=-1)

def main():
    pred_dirs = {
        'frozen': ROOT/'audit/p1_training_alignment/predict_frozen',
        'control': ROOT/'audit/p1_training_alignment/predict_control',
        'clean': ROOT/'audit/p1_clean_teacher/predict_clean',
        'feature_keep': HERE/'predict_preserve_v2',
    }
    seals = {a: json.loads((d/'seal.json').read_text()) for a,d in pred_dirs.items()}
    for a,s in seals.items():
        assert s['labels_opened'] == 0
        assert len(s['rows']) == 1869
        for r in s['rows']:
            f = pred_dirs[a]/'predictions'/f"{r['index'] if a=='feature_keep' else r['i']}.npz"
            assert sha256(f) == (r['sha256'] if a=='feature_keep' else r['sha'])
    ref_rows = seals['frozen']['rows']
    ref_identity = [(r['sample'], r['fit']) for r in ref_rows]
    for a in ['control','clean']:
        assert [(r['sample'],r['fit']) for r in seals[a]['rows']] == ref_identity
    assert [(r['sample_id'],r['fit']) for r in seals['feature_keep']['rows']] == ref_identity
    fit_patients = sorted({r['patient'] for r in ref_rows if r['fit']}, key=int)
    hold_patients = sorted({r['patient'] for r in ref_rows if not r['fit']}, key=int)
    assert len(fit_patients)==12 and hold_patients==['2','18','23','27']
    assert not set(fit_patients+hold_patients) & {'5','6','8','30'}

    # Verify historical seals and the already completed clean-teacher score record.
    prior_manifest = json.loads((ROOT/'audit/p1_clean_teacher/manifest.json').read_text())
    assert sha256(pred_dirs['frozen']/'seal.json') == prior_manifest['frozen_prediction_seal']
    assert sha256(pred_dirs['control']/'seal.json') == prior_manifest['control_prediction_seal']
    assert sha256(pred_dirs['clean']/'seal.json') == prior_manifest['clean_prediction_seal']
    old_scores = json.loads((ROOT/'audit/p1_clean_teacher/scores.json').read_text())
    assert sha256(ROOT/'audit/p1_clean_teacher/scores.json') == prior_manifest['scores.json']

    registry_path = ROOT/'audit/round12/prototype_rerun/mask_integrity_opens.jsonl'
    integrity = json.loads((ROOT/'audit/round12/prototype_rerun/STAGE_B_INTEGRITY_PASS.json').read_text())
    assert sha256(registry_path) == integrity['events_sha256']
    mask_map = {e['sample']:e for e in map(json.loads, registry_path.read_text().splitlines())
                if e['sequence']=='CT' and e['patient'] not in {'5','6','8','30'}}
    assert len(mask_map)==1869
    indices = {p:j for j,p in enumerate(fit_patients+hold_patients)}

    # The label-derived per-patient counts are kept separately for native and 224.
    scopes = [('fit12', fit_patients, True), ('heldout4', hold_patients, False)]
    acc = {scale:{scope:{a:np.zeros((len(pats),len(TAUS),3),np.int64)
                         for a in ARMS if a!='feature_keep' or True}
                   for scope,pats,_ in scopes} for scale in ['native512','224']}
    hard_acc = {scale:{scope:np.zeros((len(pats),3),np.int64)
                       for scope,pats,_ in scopes} for scale in ['native512','224']}
    reads_path = HERE/'score_reads.jsonl'
    with reads_path.open('x') as reads:
        for scope,pats,isfit in scopes:
            for r in ref_rows:
                if r['fit'] != isfit:
                    continue
                patient = r['patient']; sample = r['sample']; e = mask_map[sample]
                assert e['patient']==patient and '/train/labels/' in e['path']
                with open(e['path'],'rb') as f:
                    raw_bytes=f.read()
                reads.write(json.dumps(dict(sample=sample,patient=patient,path=e['path'],
                    sha256=e['expected_sha256'],purpose='fit12 threshold/scoring' if isfit else 'heldout4 scoring'))+'\n')
                assert hashlib.sha256(raw_bytes).hexdigest()==e['expected_sha256']
                target=np.asarray(Image.open(__import__('io').BytesIO(raw_bytes)).convert('L'))==255
                assert target.shape==(512,512)
                j=pats.index(patient)
                for a in ARMS:
                    row=seals[a]['rows'][r['i']] if a!='feature_keep' else seals[a]['rows'][r['i']]
                    file=pred_dirs[a]/'predictions'/f"{r['i']}.npz"
                    key='f1' if a=='feature_keep' else 'bits'
                    pred=load_bits(file,key)
                    assert pred.shape==(len(TAUS),512,512)
                    for k in range(len(TAUS)):
                        acc['native512'][scope][a][j,k]+=triplet(pred[k],target)
                        pp=resize224(pred[k].astype(np.float32))>=.5
                        yy=resize224(target.astype(np.float32))>=.5
                        acc['224'][scope][a][j,k]+=triplet(pp,yy)
                file=pred_dirs['feature_keep']/'predictions'/f"{r['i']}.npz"
                hard=load_bits(file,'hard')
                hard_acc['native512'][scope][j]+=triplet(hard,target)
                hard_acc['224'][scope][j]+=triplet(resize224(hard.astype(np.float32))>=.5,
                                                   resize224(target.astype(np.float32))>=.5)
            # Fit thresholds only from fit12 native patient-mean pooled IoU.
            if isfit:
                selections={}
                for a in ARMS:
                    v=percentages(acc['native512'][scope][a])[:,:,0]
                    selections[a]=int(v.mean(0).argmax())
                write_json(HERE/'thresholds_before_holdout.json',
                           {a:TAUS[k] for a,k in selections.items()})
                (HERE/'thresholds_before_holdout.sha256').write_text(
                    sha256(HERE/'thresholds_before_holdout.json')+'\n')

    # Summaries are generated only after the fit-selected threshold file is sealed.
    chosen=json.loads((HERE/'thresholds_before_holdout.json').read_text())
    selections={a:TAUS.index(chosen[a]) for a in ARMS}
    results={}; patient_rows=[]
    for scale in ['native512','224']:
        results[scale]={}
        for scope,pats,_ in scopes:
            results[scale][scope]={}
            for a in ARMS:
                allv=percentages(acc[scale][scope][a])
                k=selections[a]; fixed=TAUS.index(.30)
                selected=allv[:,k]; fixedv=allv[:,fixed]
                results[scale][scope][a]=dict(tau=chosen[a],selected_mean=selected.mean(0).tolist(),
                    selected_sd=selected.std(0,ddof=1).tolist(),fixed_030_mean=fixedv.mean(0).tolist(),
                    fixed_030_sd=fixedv.std(0,ddof=1).tolist(),
                    patients={p:{'selected':selected[i].tolist(),'fixed_030':fixedv[i].tolist()}
                              for i,p in enumerate(pats)})
                for i,p in enumerate(pats):
                    patient_rows.append([scale,scope,p,a,chosen[a],*selected[i],*fixedv[i]])
            if scope=='fit12' and scale=='native512':
                for a in ['frozen','control','clean']:
                    old=old_scores['fit12'][a]
                    now=results[scale][scope][a]['selected_mean']
                    assert abs(now[0]-old['mean'][0])<1e-6 and abs(now[1]-old['mean'][1])<1e-6
        if scale=='native512':
            results[scale]['fit12']['feature_keep']['hard']={
                'mean':percentages(hard_acc[scale]['fit12'])[:,0].mean(0).tolist(),
                'sd':percentages(hard_acc[scale]['fit12'])[:,0].std(0,ddof=1).tolist(),
                'patients':{p:percentages(hard_acc[scale]['fit12'])[i,0].tolist() for i,p in enumerate(fit_patients)}}
            results[scale]['heldout4']['feature_keep']['hard']={
                'mean':percentages(hard_acc[scale]['heldout4'])[:,0].mean(0).tolist(),
                'sd':percentages(hard_acc[scale]['heldout4'])[:,0].std(0,ddof=1).tolist(),
                'patients':{p:percentages(hard_acc[scale]['heldout4'])[i,0].tolist() for i,p in enumerate(hold_patients)}}

    write_json(HERE/'scores.json', results)
    with (HERE/'patients.csv').open('x') as f:
        w=csv.writer(f);w.writerow(['scale','scope','patient','arm','selected_tau','selected_IoU','selected_Dice','fixed030_IoU','fixed030_Dice']);w.writerows(patient_rows)
    assert len(reads_path.read_text().splitlines())==1869
    print(json.dumps({'selected_thresholds':chosen,'fit12':results['native512']['fit12'],
        'heldout4':results['native512']['heldout4'],'label_rows_opened':1869,
        'patients_excluded':['5','6','8','30']},indent=2),flush=True)

if __name__=='__main__': main()
