import json
from pathlib import Path
O=Path(__file__).resolve().parent
read=lambda n:json.loads((O/n).read_text())
S=read('summary.json');F=read('factorial.json');T=read('token_summary.json');R=read('retention_summary.json');D=read('naming_summary.json')
print('N3 native F1 seed-mean IoU/Dice; abstentions/3')
for r in S:
 if r['scale']=='native' and r['method']=='soft_f1' and r['rule']=='N3' and r['organ']!='kidney':print(r['sequence'],r['arm'],r['k'],r['organ'],*(round(100*r[m]['mean'],2) for m in ['iou','dice']),r['abstentions'])
print('T2 liver K8 all naming rules nativeF1')
for r in S:
 if r['sequence']=='T2SPIR' and r['k']==8 and r['organ']=='liver' and r['method']=='soft_f1' and r['scale']=='native':print(r['arm'],r['rule'],round(100*r['iou']['mean'],2),r['abstentions'])
print('T2 repair nativeF1 allrules')
for r in S:
 if r['arm']=='repair_full_body' and r['scale']=='native' and r['method']=='soft_f1' and r['organ']!='kidney':print(r['k'],r['rule'],r['organ'],*(round(100*r[m]['mean'],2) for m in ['iou','dice']),r['abstentions'])
print('TOKENS equalpatient means: majority all/present; fractional all/present; grid IoU')
for r in T:
 if r['organ']!='kidney':print(r['sequence'],r['frame'],r['organ'],*[round(r[a][m],2) for a,m in [('all_slices','majority'),('organ_present_slices_mean','majority'),('all_slices','equivalent'),('organ_present_slices_mean','equivalent')]],round(100*r['grid']['iou']['mean'],2))
print('RETENTION body old/new; eligible old/new')
for r in R:print(r['organ'],*[round(100*r[k],2) for k in ['old_body_pixels','new_body_pixels','old_eligible_pixels','new_eligible_pixels']])
print('Repair naming diagnostics: abstain,majorityavailable,exactmajority,exactoptimal (outof3)')
for r in D:
 if r['arm']=='repair_full_body':print(r['k'],r['organ'],r['rule'],r['selections'],r['abstained'],r['majority_available'],r['equals_majority'],r['equals_optimal'])
