from lib import *
import numpy as np
baseline=read(PF/'e0_decision.json');best=baseline['selected'];reports={};details={}
lines=['# Gate E1 · CT training results','','Primary comparison uses one train-selected threshold per arm against frozen B12 E0 at '+best+'. E0 prototypes are derived from D2 teacher masks on these same train16 images. D2 uses the label-assisted 0.30 threshold. All readouts are development results.','',
'| Arm | Seed | Batch | Selected τ | Liver IoU ± SD | Dice ± SD | Δ IoU vs E0 [99% CI] | Improved /16 | Teacher agreement | Fixed .30 IoU / Dice | Fixed .30 teacher agreement | Oracle K8 IoU | Random AUC | Code std | Cross-image cosine |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
ledger={}
for arm in arms:
 folders=[P/f'{arm}_seed{i}' for i in range(2)]
 scores=[read(f/'scores.json') for f in folders]
 selected=max(taus,key=lambda t:(np.mean([s[str(b)][t]['mean'][0] for s in scores for b in (300,500)]),float(t)))
 pass_arm=True;changes=[];gates=[];details[arm]={}
 for seed,(s,f) in enumerate(zip(scores,folders)):
  agreements=read(f/'readout/agreement.json');details[arm][seed]={}
  vals=[s[str(b)][selected]['mean'][0] for b in steps];changes.append(float(np.max(np.abs(np.diff(vals)))));pass_arm &= changes[-1]<=5
  for b in steps:
   k=str(b);r=s[k][selected];q=s[k]['0.30'];m=read(f/f'diagnostic{b:04}/monitor.json')
   extras={}
   for t,ref in [(selected,baseline['best']),('0.30',baseline['fixed'])]:
    pat=s[k][t]['patient'];pts=sorted(pat,key=int);delta=np.array([np.subtract(pat[pt],ref['patients'][pt]) for pt in pts]);boot=np.random.default_rng(20261102).integers(16,size=(10000,16))
    extras[t+'_'+str(ref['mean'][0])]=dict(delta=delta.mean(0),ci=np.quantile(delta[boot].mean(1),[.005,.995],axis=0).T,improved=(delta>0).sum(0),patient_deltas=dict(zip(pts,delta)))
   primary=next(iter(extras.values()));gain=primary['delta'][0];n=int(primary['improved'][0]);lo,hi=primary['ci'][0]
   teacher=lambda t:float(np.mean(list(agreements[k][t].values())))
   if b in (300,500):gates.append(dict(seed=seed,batch=b,gain=gain,improved=n,passed=bool(gain>=1 and n>=12)));pass_arm &= gates[-1]['passed']
   details[arm][seed][k]=dict(selected=selected,metrics=r,secondary=q,paired=extras,teacher=agreements[k],diagnostic=m)
   lines.append(f"| {arm} | {seed} | {b} | {selected} | {r['mean'][0]:.3f} ± {r['sd'][0]:.3f} | {r['mean'][1]:.3f} ± {r['sd'][1]:.3f} | {gain:+.3f} [{lo:+.3f}, {hi:+.3f}] | {n} | {teacher(selected):.3f} | {q['mean'][0]:.3f} / {q['mean'][1]:.3f} | {teacher('0.30'):.3f} | {m['k8_oracle_iou']:.3f} | {m['random']:.5f} | {m['code_std']:.5f} | {m['cross_image_cosine']:.5f} |")
  for path in [f/'score_labels.jsonl']+list(f.glob('diagnostic*/monitor_label_reads.jsonl')):
   ledger[str(path.relative_to(P))]=dict(train_rows=sum(1 for _ in path.open())-1,sha256=sha(path))
 reports[arm]=dict(selected=selected,passes=bool(pass_arm),four_decision_cells=gates,max_adjacent_delta=changes)
put(P/'snapshot_tables.json',details);put(P/'decision.json',reports);put(P/'label_ledger.json',dict(train_scoring=ledger,validation_reads=0,training_label_reads=0,preflight_ledger='pre_training/label_ledger.json'))
lines+=['','## Gate outcomes','']+[f"- {a}: {'ADVANCES' if v['passes'] else 'does not advance'}; selected threshold {v['selected']}, largest changes {v['max_adjacent_delta'][0]:.3f} / {v['max_adjacent_delta'][1]:.3f} points for seeds 0 / 1." for a,v in reports.items()]
lines+=['','## Boundary errors and area strata at the selected operating point','','| Arm | Seed | Batch | FP band/interior | FN band/interior | Tiny IoU/Dice | Medium IoU/Dice | Large IoU/Dice |','|---|---:|---:|---:|---:|---:|---:|---:|']
for a in arms:
 for seed in (0,1):
  for b in steps:
   d=details[a][seed][str(b)]['metrics'];fb,fi,nb,ni=d['errors']
   lines.append('| '+' | '.join([a,str(seed),str(b),f'{fb}/{fi}',f'{nb}/{ni}']+[' / '.join(f'{v:.2f}' for v in d['strata'][k]) for k in ['tiny','medium','large']])+' |')
lines+=['','Teacher reproduction uses >=99% agreement and <=0.10 point absolute delta from E0.','']
for a in arms:
 batch500=[details[a][i]['500'] for i in (0,1)];t=reports[a]['selected']
 for i,d in enumerate(batch500):
  agreement=np.mean(list(d['teacher'][t].values()));gain=d['metrics']['mean'][0]-baseline['best']['mean'][0]
  lines.append(f'- {a} seed {i}, batch 500: {agreement:.3f}% teacher IoU; {gain:+.3f} points versus E0; '+('meets' if agreement>=99 and abs(gain)<=.1 else 'does not meet')+' the teacher-reproduction criterion.')
lines+=['','## Provenance and limits','','All optimization was label-free. Only verified train rows were opened for snapshot scoring. Full per-patient paired deltas, bootstrap CIs, teacher agreements and secondary error counts are in training/snapshot_tables.json. The 224-pixel metric pools within each patient. The label ledger records every supervised scoring access. No validation result or external generalization is established.']
fs=[f for f in P.rglob('*') if f.is_file() and not any(n in f.parts for n in ('torch_cache','mpl','__pycache__')) and f.name not in ('suite.log','suite.lock','final_manifest.json','final_manifest.sha256')]
put(P/'final_manifest.json',{str(f.relative_to(P)):sha(f) for f in fs});seal(P/'final_manifest.json');lines+=['','Manifest SHA-256: '+sha(P/'final_manifest.json')]
(G/'REPORT.md').write_text('\n'.join(lines)+'\n');(G/'MANIFEST.sha256').write_text(sha(P/'final_manifest.json')+'  training/final_manifest.json\n'+sha(G/'REPORT.md')+'  REPORT.md\n')
