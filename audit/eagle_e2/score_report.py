"""Seal verification -> fit-label threshold selection -> frozen heldout scoring."""
from common import *
import common as env

POP=np.unpackbits(np.arange(256,dtype='B')[:,None],axis=1).sum(1).astype('B')
def combos():return [('E0',s,0) for s in [0,1]]+[('E1b',s,b) for s in [0,1] for b in [0,300,500]]
def name(c):return f'{c[0]}_seed{c[1]}_batch{c[2]}'
def directory(c):return P/f'{c[0]}_seed{c[1]}'/f'readout{c[2]:04}'
def targets(scope,stage):
 src=A/'improve/scoring_masks_224.npy';env.LABEL_ALLOWED=True
 try:f=src.open('rb',buffering=0)
 finally:env.LABEL_ALLOWED=False
 with f,(P/f'{stage}_label_reads.jsonl').open('x') as ledger:
  assert np.lib.format.read_magic(f)==(1,0);shape,order,dt=np.lib.format.read_array_header_1_0(f);assert shape==(2341,224,224) and not order and dt==np.uint8
  off=f.tell();f.seek(0);h=f.read(off);ledger.write(json.dumps(dict(stage=stage,path=str(src),type='header',bytes=off,sha256=hashlib.sha256(h).hexdigest()))+'\n')
  for i in scope:
   assert i in ALLOWED and REC[i]['patient'] not in ['5','6','8','30']
   pos=off+i*224**2;f.seek(pos);raw=f.read(224**2);assert len(raw)==224**2
   row=dict(utc=stamp(),stage=stage,path=str(src),index=i,patient=REC[i]['patient'],offset=pos,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());ledger.write(json.dumps(row)+'\n');ledger.flush()
   yield i,np.frombuffer(raw,'B').reshape(224,224)>0

def metrics(counts,indices,areas,cutoffs):
 pts=sorted({REC[i]['patient'] for i in indices},key=int);pat=np.array([REC[i]['patient'] for i in indices]);lo,hi=cutoffs
 def pooled(a):
  t,f,n=a.sum(0);return [100*float(t)/max(1,int(t+f+n)),200*float(t)/max(1,int(2*t+f+n))]
 per={pt:pooled(counts[pat==pt]) for pt in pts};v=np.array(list(per.values()));strata={}
 for key,m in [('tiny',areas<=lo),('medium',(areas>lo)&(areas<=hi)),('large',areas>hi)]:
  pp={pt:pooled(counts[m&(pat==pt)]) for pt in pts if np.any(m&(pat==pt))};vv=np.array(list(pp.values()))
  strata[key]=dict(patient=pp,mean=vv.mean(0).tolist() if len(vv) else None,slices=int(m.sum()),patients=len(pp))
 sl=np.array([pooled(a[None]) for a in counts]);slice_pat={pt:sl[pat==pt].mean(0).tolist() for pt in pts}
 return dict(patient=per,mean=v.mean(0).tolist(),sd=v.std(0,ddof=1).tolist(),strata=strata,mean_slice_patient=slice_pat,mean_slice=np.mean(list(slice_pat.values()),axis=0).tolist())

def main():
 allcomb=combos();sealed={}
 for c in allcomb:
  q=directory(c)/'seal.json';verify(q,q.with_suffix('.sha256').read_text().split()[0]);d=read(q);assert d['indices']==ALL and d['fit_indices']==FIT and d['heldout_indices']==HELD and d['label_reads']==0
  for f,h in d['files'].items():verify(q.parent/f,h)
  sealed[name(c)]=sha(q)
 put(P/'stageA_seal.json',dict(utc=stamp(),label_reads=0,protocol=sha(P/'PROTOCOL.md'),readouts=sealed));seal(P/'stageA_seal.json')
 # Read each permitted GT row exactly once per stage, after the all-prediction seal.
 fit_y={i:np.packbits(y) for i,y in targets(FIT,'fit')};fit_area=np.array([int(POP[fit_y[i]].sum()) for i in FIT]);cutoffs=np.quantile(fit_area,[1/3,2/3]).tolist()
 loc={i:j for j,i in enumerate(ALL)};results={};countsdir=P/'scoring_counts';countsdir.mkdir()
 def score_scope(scope,ys,stage):
  area=np.array([int(POP[ys[i]].sum()) for i in scope]);gt=np.stack([ys[i] for i in scope]);take=[loc[i] for i in scope]
  for c in allcomb:
   key=name(c);results.setdefault(key,{})
   for rule in ['prototype','N2','N3']:
    with np.load(directory(c)/f'{rule}.npz') as z:pred=z['masks'][:,take]
    cc=np.stack([np.stack([POP[p&gt].sum(1),POP[p&~gt].sum(1),POP[gt&~p].sum(1)],1) for p in pred]);np.save(countsdir/f'{key}_{rule}_{stage}.npy',cc)
    results[key].setdefault(rule,{})[stage]={str(t):metrics(cc[k],scope,area,cutoffs) for k,t in enumerate(TAUS)}
 score_scope(FIT,fit_y,'fit');del fit_y
 selected={}
 for kind in ['E0','E1b']:
  selected[kind]={}
  cc=[c for c in allcomb if c[0]==kind and (kind=='E0' or c[2] in [300,500])]
  for rule in ['prototype','N2','N3']:
   objective={str(t):float(np.mean([results[name(c)][rule]['fit'][str(t)]['mean'][0] for c in cc])) for t in TAUS}
   selected[kind][rule]=dict(tau=max(TAUS,key=lambda t:(objective[str(t)],t)),fit_objective=objective)
 put(P/'selected_thresholds.json',dict(utc=stamp(),scope='fit12 only',fit_patients=FITPAT,heldout_labels_read=0,cutoffs=cutoffs,selected=selected,stageA_sha256=sha(P/'stageA_seal.json')));seal(P/'selected_thresholds.json')
 put(P/'fit_results.json',results)
 held_y={i:np.packbits(y) for i,y in targets(HELD,'heldout')};score_scope(HELD,held_y,'heldout');del held_y
 put(P/'all_results.json',results)
 rows=[];comparisons=[]
 for c in allcomb:
  key=name(c);nm=read(directory(c)/'naming.json');agreement=read(directory(c)/'teacher_agreement.json');monitor=read(directory(c)/'fit_metrics.json')
  for rule in ['prototype','N2','N3']:
   for mode,t in [('selected',selected[c[0]][rule]['tau']),('fixed_0.30',.3)]:
    a=results[key][rule]['fit'][str(t)];b=results[key][rule]['heldout'][str(t)];rows.append(dict(kind=c[0],seed=c[1],batch=c[2],rule=rule,operating_point=mode,threshold=t,fit=a,heldout=b,gap=np.array(a['mean'])-b['mean'],teacher_agreement=agreement[rule][str(t)],naming=nm[rule] if rule in ['N2','N3'] else 8,monitor=monitor))
 for s in [0,1]:
  e=next(r for r in rows if r['kind']=='E0' and r['seed']==s and r['rule']=='prototype' and r['operating_point']=='selected')
  for b in [300,500]:
   v=next(r for r in rows if r['kind']=='E1b' and r['seed']==s and r['batch']==b and r['rule']=='prototype' and r['operating_point']=='selected');d={pt:float(v['heldout']['patient'][pt][0]-e['heldout']['patient'][pt][0]) for pt in HELDPAT};gain=float(np.mean(list(d.values())));improved=sum(x>0 for x in d.values());comparisons.append(dict(seed=s,batch=b,delta_per_patient=d,gain=gain,improved=improved,passes=gain>=1 and improved>=3))
 decision=dict(advances=all(v['passes'] for v in comparisons),comparisons=comparisons,n_heldout=4,no_CI=True,validation_scored=False)
 put(P/'summary.json',dict(rows=rows,decision=decision));write_report(rows,decision,selected,cutoffs)

def write_report(rows,decision,selected,cutoffs):
 lines=['# Gate E2 — internal patient generalization','',('ADVANCES: a low-power development signal; ask before any next step.' if decision['advances'] else 'DOES NOT ADVANCE under the predeclared held-out criterion. No validation scoring or longer training.'),'','Fit12: '+', '.join(FITPAT)+f' ({len(FIT)} slices). Held-out4: '+', '.join(HELDPAT)+f' ({len(HELD)} slices). Original validation 5,6,8,30 excluded. All values below are percentages at nearest224; patient pooled pixels then equal-patient mean ± sample SD. Labels: fit12 for threshold selection/scoring, heldout4 for scoring only.','', 'Historical development limitation: D2 teacher threshold .30 and F1 settings used these same sixteen patients earlier. New heads, prototypes, neighbours, K8 fits, naming and threshold selection exclude the four internal holdouts. This is not an untouched external evaluation.','', '## Main results','', '|Readout|Model|Seed|Batch|Operating point|Threshold|Fit IoU ± SD|Held-out IoU ± SD|Fit Dice ± SD|Held-out Dice ± SD|IoU gap|','|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
 for r in rows:
  a,b=r['fit'],r['heldout'];lines.append(f"|{r['rule']}|{r['kind']}|{r['seed']}|{r['batch']}|{r['operating_point']}|{r['threshold']}|{a['mean'][0]:.4f} ± {a['sd'][0]:.4f}|{b['mean'][0]:.4f} ± {b['sd'][0]:.4f}|{a['mean'][1]:.4f} ± {a['sd'][1]:.4f}|{b['mean'][1]:.4f} ± {b['sd'][1]:.4f}|{r['gap'][0]:.4f}|")
 lines+=['','## Pass comparisons (prototype, selected thresholds only)','','|Seed|Batch|Mean gain|Patients improved|Per-patient IoU gains (2,18,23,27)|Pass|','|---:|---:|---:|---:|---|---|']
 for r in decision['comparisons']:lines.append(f"|{r['seed']}|{r['batch']}|{r['gain']:.4f}|{r['improved']}/4|{r['delta_per_patient']}|{r['passes']}|")
 lines+=['','n=4 gives very low power. No confidence intervals computed; a pass is only a signal requiring external evaluation.','', '## Per-patient results','', '|Readout/model/seed/batch/operating point|Scope|Patient|IoU|Dice|','|---|---|---:|---:|---:|']
 for r in rows:
  for scope in ['fit','heldout']:
   for pt,v in r[scope]['patient'].items():lines.append(f"|{r['rule']}/{r['kind']}/{r['seed']}/{r['batch']}/{r['operating_point']}|{scope}|{pt}|{v[0]:.4f}|{v[1]:.4f}|")
 lines+=['','## Liver-area tertiles',f'Fit12 slice-area cutoffs at224: {cutoffs}. Fixed before heldout labels; same cutoffs applied to heldout. Patient-stratum pooled metrics and counts below.','', '|Readout/model/seed/batch/point|Scope|Stratum|IoU|Dice|Slices|Patients|','|---|---|---|---:|---:|---:|---:|']
 for r in rows:
  for scope in ['fit','heldout']:
   for st,v in r[scope]['strata'].items():lines.append(f"|{r['rule']}/{r['kind']}/{r['seed']}/{r['batch']}/{r['operating_point']}|{scope}|{st}|{v['mean'][0] if v['mean'] else 'NA'}|{v['mean'][1] if v['mean'] else 'NA'}|{v['slices']}|{v['patients']}|")
 lines+=['','## Teacher agreement and stability','','Teacher agreement uses fit12 predicted D2 masks only (not GT), patient mean IoU. Snapshot monitors use all fit12 codes; every50-batch panel trajectory is in E1b_seed*/monitors.jsonl.','', '|Readout/model/seed/batch/point|Teacher agreement mean|Code std|Cross-image cosine|K8 usage|N2/N3 choice|','|---|---:|---:|---:|---|---|']
 for r in rows:
  m=r['monitor'];lines.append(f"|{r['rule']}/{r['kind']}/{r['seed']}/{r['batch']}/{r['operating_point']}|{np.mean(list(r['teacher_agreement'].values())):.4f}|{m['code_std']:.8f}|{m['cross_image_cosine']:.8f}|{m['cluster_usage']}|{r['naming']}|")
 lines+=['','## Evidence and ledger','','Producer: score_report.py. Exact slice confusion counts: scoring_counts/. All grid scores and mean-slice metrics: all_results.json; fit-only choices: selected_thresholds.json. Predictions were sealed in every readout/seal.json and stageA_seal.json before label opens. Each label-row access with patient/offset/length/hash: fit_label_reads.jsonl and heldout_label_reads.jsonl. All image/feature accesses: access.jsonl. Protocol and launch hashes retained.','', 'Original validation labels: ZERO. Heldout teacher-mask reads: ZERO. Labels never enter training, K8 fitting or prototype/naming calculations.','', '## UNVERIFIED','', '- External-cohort/scanner generalization and clinical applicability; no external data accessed.','- Unbiased development generalization: prior D2/F1 choices already used these patients.','- Robustness beyond two seeds and four held-out patients.','- Effects of alternative thresholds, architectures or cues: not tested.','- No validation efficacy claim.','', 'Temporary E2 code arrays were removed only after hash-verified sealed readouts; digests and regeneration checkpoint paths remain in E1b_seed*/temporary_removal_receipt.json. All checkpoints and predictions are retained. All earlier source, experiments and artifacts remain unchanged.']
 (P/'REPORT.md').write_text('\n'.join(lines)+'\n')
 ledger=dict(fit_label_rows=len(FIT),heldout_label_rows=len(HELD),original_validation_label_rows=0,heldout_teacher_reads=0,fit_patients=FITPAT,heldout_patients=HELDPAT,predictions_sealed_before_labels=True,thresholds_sealed_before_heldout_labels=True)
 put(P/'label_ledger.json',ledger)
 manifest={str(q.relative_to(P)):sha(q) for q in P.rglob('*') if q.is_file() and q.suffix not in ['.log'] and not any(v in q.parts for v in ['torch_cache','mpl']) and q.name not in ['final_manifest.json','final_manifest.sha256','status.json','suite.lock','access.jsonl','commands.txt']}
 put(P/'final_manifest.json',dict(utc=stamp(),files=manifest,protocol=sha(P/'PROTOCOL.md')));seal(P/'final_manifest.json')
 print(json.dumps(decision),flush=True)
if __name__=='__main__':main()
