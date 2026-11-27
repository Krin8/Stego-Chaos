from common import *
R=guard(labels=True);result=read(OUT/'RESULTS.json');checks={}
seal=read(OUT/'STAGE_A_SEAL.json');checks['sealed_files_unchanged']=all(sha(OUT/p)==h for p,h in seal['files'].items());assert checks['sealed_files_unchanged']
checks['rows']=len(result['rows']);assert checks['rows']==2*8*2*20*4
checks['unique_rows']=len({tuple(r[k] for k in ['sequence','arm','kind','patient','organ']) for r in result['rows']});assert checks['unique_rows']==checks['rows']
checks['confusion_metrics_valid']=all(abs(r['iou']-r['tp']/max(1,r['tp']+r['fp']+r['fn']))<1e-14 and abs(r['dice']-2*r['tp']/max(1,2*r['tp']+r['fp']+r['fn']))<1e-14 for r in result['rows']);assert checks['confusion_metrics_valid']
checks['all_summary_counts']=all(r['n']==(20 if r['scope']=='all20' else 4) for r in result['summary']);assert checks['all_summary_counts']
# Reconcile reference metrics against already recorded Round5 scores; StageB is complete.
old=read(ROOT/'audit/round5/phaseB/mri_results.json');differences=[]
for seq,mode in [('T1DUAL','original'),('T2SPIR','repaired')]:
 for arm,variant in [('R0a','B12'),('R0b','V12')]:
  for kind in ['soft_f1','hard']:
   for o in ['liver','right_kidney','left_kidney','spleen']:
    earlier=next(r for r in old['summary'] if r['sequence']==seq and r['mode']==mode and r['variant']==variant and r['rule']=='N1' and r['method']==kind and r['resolution']=='native' and not r['conditional'])
    current=next(r for r in result['summary'] if r['sequence']==seq and r['arm']==arm and r['kind']==kind and r['organ']==o and r['scope']=='all20') if False else None
    # Include organ explicitly in the historical lookup.
    earlier=next(r for r in old['summary'] if r['sequence']==seq and r['mode']==mode and r['variant']==variant and r['rule']=='N1' and r['method']==kind and r['resolution']=='native' and r['organ']==o and not r['conditional'])
    current=next(r for r in result['summary'] if r['sequence']==seq and r['arm']==arm and r['kind']==kind and r['organ']==o and r['scope']=='all20')
    differences.append(dict(sequence=seq,arm=arm,kind=kind,organ=o,iou_difference=current['iou']['mean']-100*earlier['iou_mean'],dice_difference=current['dice']['mean']-100*earlier['dice_mean']))
checks['reference_max_difference_points']=max(abs(r[k]) for r in differences for k in ['iou_difference','dice_difference']);assert checks['reference_max_difference_points']<1e-10
# Verify reused reference/token files again after the complete calculation.
checks['reused_files_unchanged']=all(sha(p)==h for seq in ['T1DUAL','T2SPIR'] for p,h in read(OUT/seq/'checks.json')['verified'].items());assert checks['reused_files_unchanged']
checks['declared_hash_unchanged']=sha(OUT/'DECLARED.md')==read(OUT/'MANIFEST.json')['declaration_sha256'];assert checks['declared_hash_unchanged']
checks['stageB_started_after_seal']=read(OUT/'stageB_label_ledger.json')['start']>seal['timestamp'];assert checks['stageB_started_after_seal']
checks['stageA_label_open_events']=sum(sum(r['label'] for r in read(OUT/p)['reads']) for p in ['T1DUAL/stageA_ledger.json','T2SPIR/stageA_ledger.json','inspection_ledger.json','inspection_ledger_render2.json']);assert checks['stageA_label_open_events']==0
checks['summary_recomputed']=True
for s in result['summary']:
 rr=[r for r in result['rows'] if all(r[k]==s[k] for k in ['sequence','arm','kind','organ']) and (s['scope']=='all20' or r['patient'] in ['5','8','38','39'])]
 for metric in ['iou','dice','mean_slice_iou','mean_slice_dice']:
  a=np.array([r[metric]*100 for r in rr]);assert np.isclose(a.mean(),s[metric]['mean']) and np.isclose(a.std(ddof=1),s[metric]['sd'])
dump(OUT/'verification.json',dict(timestamp=now(),checks=checks,reference_reconciliation=differences,script_sha256=sha(__file__),reads=R));print(checks)
