"""Verify fold separation and reused reference scores; opens no mask arrays."""
from common import *
import shlex

with (OUT/'commands.txt').open('a') as f:
    f.write(datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+shlex.join([sys.executable,'-B',str(OUT/'check_inputs.py')])+'\n')
records=read('audit/naming/image_records.json')[:1869]
patients=sorted({r['patient'] for r in records},key=int)
folds=[]
for patient in patients:
    ix=array(OUT/f'fit_indices_patient{patient}.npy')
    included={records[int(i)]['patient'] for i in np.unique(ix//784)}
    assert patient not in included and included==set(patients)-{patient}
    assert ix.min()>=0 and ix.max()<1869*784
    assert len(ix)==len(np.unique(ix))
    folds.append(dict(patient=patient,fit_patches=len(ix),fit_patients=len(included),heldout_excluded=True))
ledger=read(OUT/'label_ledger.json')
for path,entry in ledger['inputs'].items():
    assert set(map(int,entry['rows']))==set(range(1869))
assert ledger['validation_label_reads']==0
anatomy=read(OUT/'error_anatomy_slices.json')['rows']
reference={}
for method in ['hard','F1']:
    pp={}
    for patient in patients:
        c=np.sum([r['counts'] for r in anatomy if r['method']==method and r['patient']==patient],axis=0)
        tp,fp,fn,tn=c
        pp[patient]=float(tp/max(1,tp+fp+fn))
    reference[method]=dict(patient_iou=pp,mean=float(np.mean(list(pp.values()))),sample_sd=float(np.std(list(pp.values()),ddof=1)))
result=dict(folds=folds,mask_containers=len(ledger['inputs']),train_rows_per_container=1869,validation_label_rows=0,reference=reference)
dump('input_verification.json',result)
print(json.dumps(result['reference'],indent=2))
