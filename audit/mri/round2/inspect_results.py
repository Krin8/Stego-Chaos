"""Compact diagnostic summaries, using only already-scored round2 artifacts."""
import json
from pathlib import Path
O=Path(__file__).resolve().parent
read=lambda p:json.loads((O/p).read_text())
s=read('summary.json');c=read('cluster_precision_recall.json');g=read('grid_ceilings.json')
best=[]
for seq in ['T1DUAL','T2SPIR']:
 for k in [16,32]:
  for seed in [0,1,2]:
   for o in ['liver','right_kidney','left_kidney','spleen','kidney']:
    candidates=[r for r in c if r['sequence']==seq and r['k']==k and r['seed']==seed and r['organ']==o]
    best.append(max(candidates,key=lambda r:r['iou']))
(O/'best_single_cluster_diagnostic.json').write_text(json.dumps(dict(label_use='Label-based best native hard-assignment IoU; diagnostic only, does not alter naming or predictions',rows=best),indent=2))
print('Native F1 means; primary -> new IoU/Dice; abstentions/3; cluster counts')
for r in s:
 if r['scale']=='native' and r['method']=='soft_f1' and r['organ']!='kidney':
  print(r['sequence'],r['k'],r['arm'],r['organ'],*(round(100*r[m]['mean'],2) for m in ['iou','dice']),r['abstentions'],r['cluster_counts'])
print('Best single-cluster diagnostic by mean over seeds: IoU / precision / recall')
for seq in ['T1DUAL','T2SPIR']:
 for k in [16,32]:
  for o in ['liver','right_kidney','left_kidney','spleen','kidney']:
   rr=[r for r in best if r['sequence']==seq and r['k']==k and r['organ']==o]
   print(seq,k,o,*[round(100*sum(r[m] for r in rr)/3,2) for m in ['iou','precision','recall']])
