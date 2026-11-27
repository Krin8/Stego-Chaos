"""Report saved scores and verify recorded label-read chronology; no new scoring."""
from common import *
D=OUT/'phaseB'
s=read(D/'selection_results.json');c=read(D/'confirmation_results.json');m=read(D/'mri_results.json')
stage_a_paths=sorted((D/'lopo').glob('*/*/ledger.json'))+sorted((D/'confirmation').glob('*/ledger.json'))+sorted((D/'mri').glob('*/*/ledger.json'))
checks={'stage_a_ledgers':len(stage_a_paths),'stage_a_recorded_label_reads':sum(sum(bool(r.get('label')) for r in read(p)) for p in stage_a_paths),'chronology':[]}
for seal,ledger in [('all_lopo_sealed.json','selection_label_ledger.json'),('confirmation_sealed.json','confirmation_label_ledger.json'),('mri_all_sealed.json','mri_label_ledger.json')]:
 a=read(D/seal);b=read(D/ledger);times=[r['time'] for r in b['reads'] if r['label']];first=min(times)
 checks['chronology'].append(dict(seal=seal,seal_sha256=sha(D/seal),sealed=a['timestamp'],first_label_read=first,seal_before_labels=a['timestamp']<first,ledger_hash_matches=b['stageA_manifest_sha256']==sha(D/seal)))
assert checks['stage_a_recorded_label_reads']==0
assert all(r['seal_before_labels'] and r['ledger_hash_matches'] for r in checks['chronology'])
dump(OUT/'final_label_chronology.json',checks)
fmt=lambda x:'undefined' if x is None else f'{100*x:.4f}'
lines=['# Round 5 detailed result tables','','All values are percent unless marked pp. Patient metrics pool pixels within a patient, then average patients equally. SD is sample SD. F1 denotes the fixed refinement, not the Dice metric. All cohorts informed earlier choices; all results exploratory. Producer: report_supplement.py from phaseB/selection_results.json, confirmation_results.json and mri_results.json; no masks opened.','','## B2 per-patient primary F1 IoU','','| Patient | '+' | '.join(['B6','B7','B8','B9','B10','B11','B12','V12'])+' |','|'+'---|'*9]
for p in s['patients']:
 vals=[next(r['iou'] for r in s['rows'] if r['patient']==p and r['variant']==v and r['method']=='F1' and r['resolution']==224) for v in ['B6','B7','B8','B9','B10','B11','B12','V12']]
 lines.append('| '+p+' | '+' | '.join(map(fmt,vals))+' |')
lines+=['','## B3 summary, all four patients','','| Variant | Resolution | Method | IoU mean ± SD | Dice mean ± SD | Abstentions | Conditional IoU / Dice |','|---|---|---|---|---|---|---|']
confirmation_summary=[]
for v in ['B12','V12']:
 for res in [224,512]:
  for method in ['hard','F1']:
   rs=[r for r in c['rows'] if r['variant']==v and r['resolution']==res and r['method']==method];a=np.array([[r['iou'],r['dice']] for r in rs]);q=[r for r in rs if not r['abstained']];b=np.array([[r['iou'],r['dice']] for r in q]);mu=a.mean(0);sd=a.std(0,ddof=1);conditional=b.mean(0).tolist() if len(q) else [None,None]
   record=dict(variant=v,resolution=res,method=method,iou_mean=float(mu[0]),iou_sd=float(sd[0]),dice_mean=float(mu[1]),dice_sd=float(sd[1]),abstentions=4-len(q),conditional_n=len(q),conditional_mean=conditional);confirmation_summary.append(record)
   lines.append(f'| {v} | {res} | {method} | {fmt(mu[0])} ± {fmt(sd[0])} | {fmt(mu[1])} ± {fmt(sd[1])} | {4-len(q)}/4 | {fmt(conditional[0])} / {fmt(conditional[1])} |')
dump(OUT/'confirmation_summary.json',confirmation_summary)
lines+=['','## B4 paired MRI contrasts: V12 minus B12, native soft F1','','Abstentions are scored as empty masks. Each interval resamples the same 20 patients in both variants; 10,000 paired bootstrap draws, seed20261012. No MRI result triggers a new choice.','','| Sequence / condition | Naming | Organ | Mean IoU difference pp | 95% CI | 99% CI |','|---|---|---|---:|---|---|']
for r in m['paired_contrasts']:
 if r['method']=='soft_f1' and r['resolution']=='native':
  lines.append(f"| {r['sequence']} / {r['mode']} | {r['rule']} | {r['organ']} | {r['mean_gain_points']:.4f} | [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | [{r['ci99'][0]:.4f}, {r['ci99'][1]:.4f}] |")
lines+=['','## B4 optimistic label-assisted diagnostic','','The subset is chosen using pooled labels of the same 20 MRI patients being scored. These are hard-assignment diagnostic scores, without F1 refinement, and are not label-free inference results.','','| Sequence / condition | Variant | Organ | Selected subset | IoU mean ± SD | Dice mean ± SD |','|---|---|---|---|---|---|']
oracle_summary=[]
keys=sorted({(r['sequence'],r['mode'],r['variant'],r['organ']) for r in m['oracle']})
for key in keys:
 rs=[r for r in m['oracle'] if (r['sequence'],r['mode'],r['variant'],r['organ'])==key];a=np.array([[r['iou'],r['dice']] for r in rs]);mu=a.mean(0);sd=a.std(0,ddof=1);oracle_summary.append(dict(zip(['sequence','mode','variant','organ'],key),subset=rs[0]['subset'],iou_mean=float(mu[0]),iou_sd=float(sd[0]),dice_mean=float(mu[1]),dice_sd=float(sd[1])))
 lines.append(f'| {key[0]} / {key[1]} | {key[2]} | {key[3]} | {rs[0]["subset"]} | {fmt(mu[0])} ± {fmt(sd[0])} | {fmt(mu[1])} ± {fmt(sd[1])} |')
dump(OUT/'mri_oracle_summary.json',oracle_summary)
lines+=['','## B4 frozen naming decisions','','| Sequence / condition | Variant | N1 | N2 | N3 |','|---|---|---|---|---|']
for p in sorted((D/'mri').glob('*/*/*/fit.json')):
 r=read(p);lines.append(f"| {r['sequence']} / {r['mode']} | {r['variant']} | {r['N1']} | {r['N2']} | {r['N3']} |")
lines+=['','## Recorded label-read chronology','','| Stage | Prediction seal UTC | First recorded label read UTC | Seal before labels |','|---|---|---|---|']
for r in checks['chronology']:lines.append(f"| {r['seal']} | {r['sealed']} | {r['first_label_read']} | {r['seal_before_labels']} |")
lines+=['',f"{checks['stage_a_ledgers']} CT/MRI fitting-and-prediction ledgers contain zero recorded label-file reads. See final_label_chronology.json. This verifies these current executions, not the missing historical VERIFY4 ledger."]
(OUT/'RESULT_TABLES.md').write_text('\n'.join(lines)+'\n')
p=OUT/'ROUND5.md';text=p.read_text();text=text.replace('## Live execution checkpoint','## Execution checkpoint (completed)');text=text.replace('LOPO fits remain in progress; no layer-selection masks/scores opened. Latest counts come from phase_b_live_status.py and phaseB_progress.log.','All 128 LOPO fits completed and sealed before selection scoring. B3 and B4 completed under their separate shared prediction seals; final_label_chronology.json verifies first recorded mask reads followed the seals.')
text+='\n## Detailed tables and interpretation\n\nSee [RESULT_TABLES.md](RESULT_TABLES.md) for the CT per-patient LOPO table, confirmation summaries, MRI paired confidence intervals, optimistic subset diagnostics, exact naming decisions and seal/read chronology. The full-resolution and secondary hard-assignment tables remain in the cited machine-readable outputs.\n\nV12 passes the declared CT selection and confirmation gates. MRI transfer is mixed: native liver IoU improves under the original T1/T2 preprocessing, but repaired-T2 N3 abstains for liver in V12, producing zero. N1-only improved repaired-T2 liver scoring does not rescue the declared N3 result. N3 abstains on both kidneys and spleen for both variants in all three MRI conditions; conditional scores there are undefined (n=0), not successful zero-error predictions. No alternative was selected on these MRI scores.\n\nA4 optional naming-helper limitations are in A4_NAMING_HELPER_FINDING.md; label-ledger scope qualifications are in LABEL_LEDGER_SCOPE.md. Historical source identity and historical VERIFY4 chronology remain UNVERIFIED. No additional data or parameter tuning was introduced.\n'
p.write_text(text)
print('SUPPLEMENT_COMPLETE',json.dumps(checks))
