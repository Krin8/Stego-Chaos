from pathlib import Path
import hashlib,json,datetime
p=Path(__file__).resolve().parent;gate=p.parent
def read(k):return json.loads((p/k).read_text())
def opt(k):return read(k) if (p/k).exists() else None
def sha(q):
 with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(q,x):q.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
cue=read('cue_summary.json');rows=read('init_checks.json');e=opt('e0_decision.json');replay=opt('e0_replay.json');bench=opt('benchmarks.json') or {};mon=opt('monitor.json');pilot=opt('snapshot_cost.json');seal=read('e0_seal.json')
bounds={};lines=[];fail=[]
for seed in (0,1):
 x=[v for v in rows if v['seed']==seed]
 bounds[str(seed)]=dict(n=len(x),a=sum(v['sum_bitwise'] and v['residual']==0 for v in x),b=max(v['token'] for v in x),c=max(v['soft'] for v in x),all=max(v['all_classes'] for v in x),d=sum(v['native_differences']==v['scored_differences']==0 for v in x),changed_native=sum(v['native_differences'] for v in x),analytic=all(v['analytic'] for v in x))
 z=bounds[str(seed)]
 if not(len(x)==z['a']==z['d']==8 and z['b']<=1e-6 and z['c']<=1e-6 and z['analytic']):fail.append(f'Initialization criteria failed, seed {seed}')
for a in ['E1a','E1b','E1c']:
 if bench.get(a,{}).get('batches')!=20:fail.append(f'{a} failed to complete its 20-batch timing.')
if not mon:fail.append('T0 monitor setup was not verified.')
if not replay or not e or any(replay['different_pixels'].values()):fail.append('Independent E0 replay unverified or mismatched.')
if not pilot:fail.append('Full readout encoding cost unverified.')
projection=None
if pilot and mon and all('seconds' in bench.get(a,{}) for a in ('E1a','E1b','E1c')):
 # Conservatively charge two medoid fits, full teacher replay and seven-threshold inference to each snapshot.
 training=sum(bench[a]['seconds']*50 for a in bench)
 snapshots=30*(seal['fit_seconds']+seal['seconds']+pilot['projected_encode_train16_seconds']+mon['seconds'])
 projection=dict(dry_compute_hours=training/3600,readout_hours=snapshots/3600,total_hours=(training+snapshots)/3600,
   excludes='Adam step, full-run device contention and incidental launch overhead',snapshot_count=30)
 if projection['total_hours']>12:fail.append('12-hour projected runtime exceeded; approval required.')
ledger={}
for f in ['grid_label_reads.jsonl','monitor_label_reads.jsonl']:
 if (p/f).exists():
  rr=[json.loads(x) for x in (p/f).read_text().splitlines()]
  ledger[f]=dict(header_entries=1,row_reads=len(rr)-1,patients=len(set(x['patient'] for x in rr[1:])),indices_unique=len(set(x['index'] for x in rr[1:])),sha256=sha(p/f))
put(gate/'label_ledger.json',dict(stages=ledger,validation_row_reads=0,optimizer_steps=0,protocol_amended_before_first_ground_truth_read=True,uses='Train-only scoring; threshold selection on sealed E0 score grid; diagnostic K8 oracle and AUC. Cue fitting, identity checks, timings and E0 replay use no labels.'))
put(p/'decision.json',dict(bounds=bounds,failures=fail,projection=projection,optimizer_steps=0))
lines=['# Gate E1 · consolidated preflight','',('Stopped before training. '+' '.join(fail) if fail else 'The preflight passed. No optimizer steps have been taken.'),'',
'## Numerical amendment','', 'The amendment followed the exact-bit failure, before any optimizer step or ground-truth label read. E0 uses the frozen B12 final-block output tokens. The head has 2,360,832 trainable parameters. Both seeds use the same eight training slices. The tolerances apply to maximum absolute errors; the final native and scoring masks must match exactly.','',
'| Seed | Exact zero residual and sum | Max token error | Max liver soft error | Max all-class soft error | Exact masks at 0.30 | Changed native pixels |','|---|---:|---:|---:|---:|---:|---:|']
for k,z in bounds.items():lines.append(f"| {k} | {z['a']}/8 | {z['b']:.9g} | {z['c']:.9g} | {z['all']:.9g} | {z['d']}/8 | {z['changed_native']} |")
lines+=['','## D2 cue','',f"Native D2 was regenerated from sealed inputs. All {cue['parity']} train predictions matched R4 at 224 bitwise. At least 128 of each cell’s 256 pixels must belong to body and at least 128 to D2 for a liver patch. Air takes precedence; remaining in-body patches retain the original K8 ID. Teacher threshold 0.30 was selected on these training patients. Independent S and E0 fits changed {cue['medoid_changes']} medoid indices.",'','| Class | Patches | Slices present |','|---|---:|---:|']
for i,n in enumerate(cue['counts']):lines.append(f"| {('K'+str(i)) if i<8 else ('Liver' if i==8 else 'Air')} | {n:,} | {cue['slice_presence'][i]} |")
lines+=['','## E0 train16 prototype readout','', 'The previous E1 stopped before E0 scoring. This is the first measured E1 prototype baseline. The earlier 85.566854% R4 number scores K8-centre D2. The methods share B12 input and downstream morphology.','']
if e:
 lines+=['| Threshold | Patient-mean pooled IoU ± sample SD (%) | Dice ± sample SD (%) |','|---|---:|---:|']
 for tau,z in sorted(read('e0_metrics.json').items(),reverse=True):
  lines.append(f"| {tau}{' (fixed)' if tau=='0.30' else ''}{' (selected)' if tau==e['selected'] else ''} | {z['mean'][0]:.4f} ± {z['sd'][0]:.4f} | {z['mean'][1]:.4f} ± {z['sd'][1]:.4f} |")
 lines+=['','| Operating point | Tiny IoU / Dice | Medium IoU / Dice | Large IoU / Dice |','|---|---:|---:|---:|']
 for k in sorted({'0.30',e['selected']},reverse=True):
  z=read('e0_metrics.json')[k];lines+=['| '+k+' | '+' | '.join(' / '.join(f'{v:.3f}' for v in s['mean']) for s in z['strata'].values())+' |']
agree=opt('e0_teacher_agreement.json')
if agree:
 lines+=['','Prediction-only patient-mean IoU agreement with the D2 teacher at E0 thresholds: '+', '.join(f"{k}: {v['mean']:.3f} ± {v['sd']:.3f}%" for k,v in agree.items())+'.']
if replay:lines+=['',f"Independent second medoid fit and E0 prediction replay: {replay['slices']} slices; maximum centre difference {replay['center_max_error']}; 224-mask pixel differences by threshold {replay['different_pixels']}. Equal predictions imply identical pooled scores against the same labels without opening them again."]
lines+=['','## Timing and monitor checks','', 'Twenty real batches per arm, seed 0, batch 16, MPS, synchronized forward and backward with no optimizer step. The benchmark checks finite gradients and equality of weights before and after. This measures gradient computation only; it does not measure parameter updates or later learned states. Both NCE directions use medoids; E1b keeps the within-view term, E1c adds the cross-view term (local paper Sec. 3.3.2 Eqs. 4–6 and vendor/modules.py lines 494–525).','',
'| Arm | Completed dry batches | Wall seconds | Outcome |','|---|---:|---:|---|']
for a in ['E1a','E1b','E1c']:
 z=bench.get(a,{})
 lines.append(f"| {a} | {z.get('batches','unverified')} | {z['seconds'] if 'seconds' in z else '—'} | {('Passed' if 'seconds' in z else z.get('error','missing').strip().splitlines()[-1])} |")
if mon:lines+=['',f"T0 diagnostic exercise on frozen E0 codes (200 fixed train anchors): K8 oracle liver IoU {mon['k8_oracle_iou']:.3f}%, random cross-image AUC {mon['random']:.5f}, code std {mon['code_std']:.6f}, cross-image cosine {mon['cross_image_cosine']:.6f}. Code width is inferred as 768; sampling, mapping and pair labels use the original T0 definitions. This oracle uses train ground truth for mapping and scoring and is separate from the deployable prototype baseline."]
if projection:lines+=['',f"Projected total {projection['total_hours']:.2f} h: six runs at 500 batches {projection['dry_compute_hours']:.2f} h, 30 snapshot readouts {projection['readout_hours']:.2f} h. Each readout is charged one train16 encoding extrapolated from 64 real slices, measured double prototype-fit/teacher-replay and seven-threshold prediction times, plus the T0 diagnostic time. Conservative work estimate, not an observed end-to-end time."]
lines+=['','## Label ledger','',str(ledger),'','Validation labels opened: zero. Optimizer steps: zero. No experimental arm scores, student trajectories, efficacy decision or held-out result can be reported from preflight. Raw evidence and full exceptions are in preflight/.']
if fail:lines+=['','## Failed or unverified prerequisites','']+['- '+f for f in fail]
excluded={'MANIFEST.sha256','manifest.json','REPORT.md'}
files=[q for q in gate.rglob('*') if q.is_file() and not (q.parent==gate and q.name in excluded) and not any(s in q.parts for s in ['e0_masks','mpl','torch_cache','__pycache__'])]
put(gate/'manifest.json',{str(q.relative_to(gate)):sha(q) for q in files})
h=sha(gate/'manifest.json');lines+=['',f'Evidence manifest SHA-256: `{h}`. Individual scored-grid masks are covered by e0_seal.json.']
(gate/'REPORT.md').write_text('\n'.join(lines)+'\n')
(gate/'MANIFEST.sha256').write_text(h+'  manifest.json\n'+sha(gate/'REPORT.md')+'  REPORT.md\n')
