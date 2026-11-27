"""Declared post-hoc correlations from stored case-level descriptive measurements."""
from pathlib import Path
import os
os.environ['MPLCONFIGDIR']=str(Path(__file__).resolve().parent/'mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json,csv
import numpy as np
from scipy.stats import spearmanr,pearsonr
from common import *
ids,records=start('correlations')
hu={r['case']:r for r in json.loads((OUT/'hu_by_case.json').read_text())};assert set(hu)==set(ids)
cases={c:json.loads((B/'cases'/f'{c}.json').read_text()) for c in ids}
variables=[('total_slices','Total slice count (header)'),('liver_bearing_slices','Liver-bearing slice count (label-derived)'),('mean_liver_HU','Mean liver HU (label-derived)')]
rows=[]
for scope in ['primary','secondary']:
 fig,axes=plt.subplots(5,3,figsize=(15,20))
 for ri,arm in enumerate(ARMS):
  for col,(variable,label) in enumerate(variables):
   eligible=[c for c in ids if hu[c][variable] is not None and cases[c]['arms'][arm][scope] is not None]
   x=np.array([hu[c][variable] for c in eligible]);y=np.array([100*cases[c]['arms'][arm][scope]['iou'] for c in eligible]);rho=float(spearmanr(x,y).statistic);r=float(pearsonr(x,y).statistic)
   rows.append(dict(policy=scope,arm=arm,variable=variable,n=len(eligible),spearman_rho=rho,pearson_r=r,label_derived=variable!='total_slices',scores_use_labels=True))
   ax=axes[ri,col];ax.scatter(x,y,s=23,color='#276C96',alpha=.75)
   for c,xx,yy in zip(eligible,x,y):
    if c in FAILURES[:3]:ax.annotate(c[5:],(xx,yy),fontsize=7,xytext=(3,3),textcoords='offset points')
   ax.set(xlabel=label,ylabel=f'{arm} liver IoU (%)',title=f'{scope}: rho={rho:.3f}; r={r:.3f}');ax.grid(alpha=.2)
 fig.suptitle('EXPLORATORY / POST-HOC — all 40 CT cases; no tuning\nAnnotated points: the three user-specified sensitivity cases; source: hu_by_case.json + sealed Round13 scores',fontsize=13)
 fig.tight_layout(rect=(0,0,1,.96));fig.savefig(OUT/'figures'/f'{scope}_relations.png',dpi=130);plt.close(fig)
save('relations.json',rows)
with (OUT/'case_covariates.csv').open('x',newline='') as f:
 fields=[k for k in hu[ids[0]] if k!='label_derived'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:hu[c][k] for k in fields} for c in ids)
print('All declared score relations and plots saved; no additional label opens',flush=True)
