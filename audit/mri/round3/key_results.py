import json
from pathlib import Path
O=Path(__file__).resolve().parent;read=lambda n:json.loads((O/n).read_text());S=read('summary.json');D=read('naming_diagnostics.json');R=read('retention.json');T=read('token_summary.json')
def one(**kw):return next(r for r in S if all(r[k]==v for k,v in kw.items()))
common=dict(sequence='T2SPIR',k=8,rule='N3',organ='liver',scale='native',method='soft_f1');before=one(arm='full_frame_body',**common);after=one(arm='repair_full_body',**common)
oracles=[]
for k in [8,16]:
 for organ in ['liver','spleen','kidney']:
  rr=[r for r in D if r['arm']=='repair_full_body' and r['rule']=='N1' and r['k']==k and r['organ']==organ]
  oracles.append(dict(k=k,organ=organ,**{m:sum(r[m] for r in rr)/3 for m in ['optimal_iou','optimal_precision','optimal_recall']}))
p15={r['organ']:{k:r[k]/r['organ_pixels'] for k in ['old_body_pixels','new_body_pixels','old_eligible_pixels','new_eligible_pixels']} for r in R if r['patient']=='15'}
t={r['frame']:r for r in T if r['sequence']=='T2SPIR' and r['organ']=='liver'}
v=dict(repair_liver=after,old_fullframe_liver=before,gain={m:after[m]['mean']-before[m]['mean'] for m in ['iou','dice']},patient15_score=next(p for p in after['patients'] if p['patient']=='15'),patient15_retention=p15,oracle_diagnostics=oracles,token_majority_reduction=1-t['full_frame']['all_slices']['majority']/t['original_crop']['all_slices']['majority'],token_evidence=t,sources=['summary.json','naming_diagnostics.json','retention.json','token_summary.json'])
(O/'key_results.json').write_text(json.dumps(v,indent=2));print('Key results saved')
