"""Pre-training fixed-reference readout seed variability; no head training."""
from readout import *
import time
plan,records,target,score_fn=context()
tokens=array('audit/improve/B2_448_features.npy')
x=np.stack([tokens[i] for i in plan['anchors']])
results=[]
for seed in [0,1,2]:
    start=time.monotonic()
    r=fit_readout(x,seed,score_fn,f'baseline_seed{seed}')
    r['seconds']=time.monotonic()-start
    dump(f'baseline_seed{seed}.json',r)
    results.append(r)
    print(seed,r['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean'],r['seconds'],flush=True)
scores=np.array([r['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean']*100 for r in results])
dump('baseline_spread.json',dict(producer='baseline_spread.py',iou_percent=scores,seed_sample_sd_pp=float(scores.std(ddof=1)),
    proposed_pass_threshold_iou_percent=68.4+float(scores.std(ddof=1)),labels='Only the fixed 200 train labels, for oracle mapping and scoring; never fit or gradients.',
    seed0_prior_iou_percent=68.4199,seed0_reproduction_difference_pp=float(scores[0]-68.4199),
    definition_status='Operational definition predeclared in PROTOCOL.md before training; no user answer is implied.'))
