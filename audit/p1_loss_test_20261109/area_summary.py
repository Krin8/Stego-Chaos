"""Summarize hard/F1 predicted areas from the sealed arrays; no labels read."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
p=HERE/'predict_preserve_v2'
seal=json.loads((p/'seal.json').read_text())
out={}
for fit in (True,False):
    rows=[r for r in seal['rows'] if r['fit']==fit]
    hard=[];f05=[];f03=[]
    for r in rows:
        with np.load(p/'predictions'/r['file'],allow_pickle=False) as z:
            hard.append(np.unpackbits(z['hard'],axis=-1,count=512).sum())
            f=np.unpackbits(z['f1'],axis=-1,count=512)
            f05.append(f[0].sum());f03.append(f[2].sum())
    def stat(a):
        a=np.asarray(a)
        return {'mean_px':float(a.mean()),'median_px':float(np.median(a)),
                'p10_px':float(np.quantile(a,.1)),'p90_px':float(np.quantile(a,.9))}
    out['fit12' if fit else 'heldout4']={'hard':stat(hard),'F1_tau_0.50':stat(f05),
        'F1_tau_0.30':stat(f03),'F1_to_hard_area_ratio_tau_0.50':float(np.sum(f05)/np.sum(hard)),
        'F1_to_hard_area_ratio_tau_0.30':float(np.sum(f03)/np.sum(hard))}
(HERE/'area_summary.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
