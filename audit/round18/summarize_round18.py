"""Summarize fixed held-out readouts. Does not open images or labels."""
import json,hashlib,datetime
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent;R=A.parents[1];S=Path.home()/'stego_scratch/round18';O=S/'stageB'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):p=Path(p);p.write_text(json.dumps(x,sort_keys=True,indent=2)+'\n');return sha(p)
M=read(S/'STAGE_A_MANIFEST.json');assert sha(S/'STAGE_A_MANIFEST.json')==(S/'STAGE_A_MANIFEST.sha256').read_text().split()[0]
orgs=['liver','spleen'];cases=sorted(M['DEV_cases']);rows=[];selected=[];inputs={}
def metrics(counts):
    tp,fp,fn,tn=counts
    return dict(iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.)
for fid in range(5):
    sp=A/'selections'/f'fold_{fid}.json';selection=read(sp);assert sha(sp)==sp.with_suffix('.sha256').read_text().strip();inputs[str(sp)]=sha(sp);selected.append(selection)
    for case in M['folds'][str(fid)]:
        p=O/'counts'/f'fold_{fid}'/(case+'.json');u=read(p);assert sha(p)==p.with_suffix('.sha256').read_text().strip();assert u['role']=='heldout';inputs[str(p)]=sha(p)
        for org in orgs:rows.append(dict(case=case,fold=fid,arm='Round16-reference',organ=org,**u['baseline'][org]))
        for arm,configuration in selection['selected'].items():
            for oi,org in enumerate(orgs):
                co=configuration['organs'][org];key=co['candidate'];ti=co['threshold_index'];e=u['candidates'][key];counts=e['counts'][oi][ti]
                abstained=False
                if key.startswith(('global-','roi-')):
                    family,ks=key.split('-K');name=S/'kmeans_v2'/family/'naming'/f'fold_{fid}'/f'K{ks}'/'naming.json';nr=read(name)
                    assert sha(name)==M['files'][str(name)];abstained=nr['N3'][org] is None
                rows.append(dict(case=case,fold=fid,arm=arm,organ=org,candidate=key,threshold=co['threshold'],counts=counts,**metrics(counts),abstained=abstained,
                    empty_gt_slices=e['empty_gt_slices'][oi],empty_gt_fp_pixels=e['empty_gt_fp_pixels'][oi][ti],empty_gt_fp_slices=e['empty_gt_fp_slices'][oi][ti],empty_prediction_slices=e['empty_prediction_slices'][oi][ti]))
arms=list(dict.fromkeys(r['arm'] for r in rows));rng=np.random.default_rng(20261112);bootstrap=rng.integers(0,len(cases),(10000,len(cases)));summaries=[];foldtables=[]
for arm in arms:
    for org in orgs:
        values=sorted([r for r in rows if r['arm']==arm and r['organ']==org],key=lambda r:r['case']);assert [r['case'] for r in values]==cases
        base=sorted([r for r in rows if r['arm']=='Round16-reference' and r['organ']==org],key=lambda r:r['case'])
        x=np.array([r['iou'] for r in values]);d=np.array([r['dice'] for r in values]);delta=x-np.array([r['iou'] for r in base]);ci=np.quantile(delta[bootstrap].mean(1),[.005,.995])*100
        accepted=[r for r in values if not r['abstained']]
        summaries.append(dict(arm=arm,organ=org,n=len(values),mean_iou=float(x.mean()*100),sd_iou=float(x.std(ddof=1)*100),mean_dice=float(d.mean()*100),sd_dice=float(d.std(ddof=1)*100),
            paired_delta_vs_R16=float(delta.mean()*100),ci99_delta_vs_R16=ci.tolist(),patients_improved=int((delta>0).sum()),abstentions=sum(r['abstained'] for r in values),
            conditional_n=len(accepted),conditional_iou=float(np.mean([r['iou'] for r in accepted])*100) if accepted else None,
            empty_gt_fp_pixels=sum(r['empty_gt_fp_pixels'] for r in values),empty_gt_fp_slices=sum(r['empty_gt_fp_slices'] for r in values),empty_gt_slices=sum(r['empty_gt_slices'] for r in values),empty_prediction_slices=sum(r['empty_prediction_slices'] for r in values)))
        for fid in range(5):
            v=[r for r in values if r['fold']==fid];foldtables.append(dict(fold=fid,arm=arm,organ=org,n=len(v),mean_iou=float(np.mean([r['iou'] for r in v])*100),mean_dice=float(np.mean([r['dice'] for r in v])*100),abstentions=sum(r['abstained'] for r in v)))
eligible=[s['arm'] for s in summaries if s['organ']=='spleen' and s['arm']!='Round16-reference' and s['mean_iou']>=40]
result=dict(status='EXPLORATORY development; label-free inference with label-assisted development choices',scope='every third slice over whole DEV volume; native512 pooled per case',summary=summaries,per_case=rows,per_fold=foldtables,selections=selected,bootstrap=dict(seed=20261112,resamples=10000,CI=99,unit='paired patient'),part_c=dict(eligible=eligible,all_slice_required=bool(eligible),teacher_generation_complete=False),source_hashes=inputs)
dump(A/'RESULTS_SAMPLED.json',result)
lines=['# Round 18 sampled-development results','',result['status']+'.','',result['scope']+'. All scores are unconditional.','',
       '| Arm | Organ | IoU ± SD (%) | Dice ± SD (%) | Δ vs R16 [99% CI] (points) | Abstentions /128 |',
       '|---|---|---:|---:|---:|---:|']
for s in summaries:
    lo,hi=s['ci99_delta_vs_R16'];lines.append(f"| {s['arm']} | {s['organ']} | {s['mean_iou']:.2f} ± {s['sd_iou']:.2f} | {s['mean_dice']:.2f} ± {s['sd_dice']:.2f} | {s['paired_delta_vs_R16']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {s['abstentions']} |")
lines+=['','Per-case values, all grids, selection records, conditional rows, fold results and empty-slice false positives are in RESULTS_SAMPLED.json and the hash-bound source count tables.','',
        'Part C: '+('all-slice spleen teacher generation is required; sampled reporting is not completion of Round 18.' if eligible else 'no arm reaches the declared 40% gate; no clean spleen teacher exists under this gate.'),
        '', 'Round 17 supervised probes are diagnostic ceilings, not competing label-free methods. Their recorded values remain descriptive context only.','',
        'UNVERIFIED: external transfer; clinical suitability; true patient independence beyond the declared metadata grouping. TEST and MRI remain excluded.']
(A/'SAMPLED_REPORT.md').write_text('\n'.join(lines)+'\n')
print('SAMPLED_RESULTS_WRITTEN','PART_C_REQUIRED',bool(eligible),eligible,flush=True)
