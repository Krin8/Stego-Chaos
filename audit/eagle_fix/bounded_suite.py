"""Run only the pre-declared sequence and gates, never validation scoring."""
from common import *
import subprocess
from report import write_report

def main():
    seal=read(OUT/'protocol_seal.json')
    for p,h in seal['files'].items():assert sha(ROOT/p)==h,(p,'protocol file changed')
    assert read(OUT/'input_preflight.json')['passed']
    assert read(OUT/'readout_verification.json')['validation_row_rejected']
    spread=read(OUT/'baseline_spread.json')['seed_sample_sd_pp'];threshold=68.4+spread
    runs=[]
    def run(arm,seed):
        name=f'{arm}_seed{seed}'
        dump('suite_status.json',dict(state='running',run=name,completed=runs))
        write_report()
        command=f'python3 audit/eagle_fix/train_bounded.py --arm {arm} --seed {seed}'
        subprocess.run([sys.executable,str(OUT/'run_logged.py'),command],check=True,cwd=ROOT)
        runs.append(name);write_report()
    def point(arm,seed):
        r=read(OUT/f'{arm}_seed{seed}/batch1000_readout.json')
        return dict(iou=100*r['per_patient']['optimal']['patient_summary']['pooled']['liver_iou']['mean'],auc=r['code_metrics']['random'])
    def improves(p,control,margin):return p['iou']>control['iou']+margin and p['auc']>=control['auc']
    run('control',0);run('color',0);run('negative',0)
    control=point('control',0);p0={a:point(a,0) for a in ['color','negative']}
    replicas=[]
    for arm in ['color','negative']:
        if improves(p0[arm],control,0):run(arm,1);replicas.append(arm)
    combined=all(improves(p0[a],control,spread) for a in ['color','negative'])
    if combined:
        run('combined',0);p0['combined']=point('combined',0)
        if improves(p0['combined'],control,0):run('combined',1);replicas.append('combined')
    passing=[];points={}
    for arm,p in p0.items():
        points[arm]={'seed0':p,'replicated':arm in replicas}
        if arm in replicas:
            q=point(arm,1);points[arm]['seed1']=q
            if all(v['iou']>=threshold and v['auc']>=.95 for v in [p,q]):passing.append(arm)
    order=['color','negative','combined']
    selected=max(passing,key=lambda a:(min(points[a][s]['iou'] for s in ['seed0','seed1']),min(points[a][s]['auc'] for s in ['seed0','seed1']),-order.index(a))) if passing else None
    dump('decision.json',dict(threshold_iou_percent=threshold,auc_threshold=.95,control=control,points=points,
        combined_eligible=combined,passing=passing,selected=selected,selected_seed=0 if selected else None,selected_batch=1000 if selected else None,
        outcome='PASS_TRAIN_GATE; final single validation pending frozen fit/prediction' if selected else 'FAILURE: no corrected configuration passed the pre-declared replicated train gate; validation remains closed',
        validation_labels_opened=0,run_names=runs))
    dump('suite_status.json',dict(state='training_complete',completed=runs,validation='pending only if pass; otherwise not permitted'))
    write_report()

if __name__=='__main__':
    try:main()
    except Exception as e:
        dump('suite_status.json',dict(state='stopped_on_error',error=repr(e),automatic_restart=False))
        write_report();raise
