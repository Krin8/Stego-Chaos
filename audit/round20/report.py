from common import *
import csv
def aggregate(rows):
 return dict(n=len(rows),**{m:dict(mean=float(np.mean([x[m] for x in rows]))*100,sd=float(np.std([x[m] for x in rows],ddof=1))*100,min=float(min(x[m] for x in rows))*100,max=float(max(x[m] for x in rows))*100) for m in ['iou','dice']},empty_gt_fp_pixels=sum(x.get('empty_gt_fp_pixels',0) for x in rows),empty_gt_fp_slices=sum(x.get('empty_gt_fp_slices',0) for x in rows),empty_gt_slices=sum(x.get('empty_gt_slices',0) for x in rows),outside_range_fp=sum(x.get('outside_range_fp',0) for x in rows),FP=sum(x.get('counts',[0,0,0])[1] for x in rows))
def contrast(a,b):
 assert len(a)==len(b)==128;out={}
 for metric in ['iou','dice']:
  diff=np.array([x[metric]-y[metric] for x,y in zip(a,b)])*100;rng=np.random.RandomState(SEED);boot=diff[rng.randint(0,len(diff),(10000,len(diff)))].mean(1)
  out[metric]=dict(delta=float(diff.mean()),CI99=np.quantile(boot,[.005,.995]).tolist(),improved=int((diff>0).sum()),ties=int((diff==0).sum()))
 return out
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])
def fmt(s):return f"{s['mean']:.2f} ± {s['sd']:.2f}"
def delta(d):return f"{d['delta']:+.2f} [{d['CI99'][0]:+.2f}, {d['CI99'][1]:+.2f}]"
def csvwrite(path,rows):
 keys=list(dict.fromkeys(k for row in rows for k in row));path.parent.mkdir(exist_ok=True)
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
  for row in rows:w.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
def run():
 cases=sorted(DEV);data={c:json.loads((A/'counts'/(c+'.json')).read_text()) for c in cases};probes=[x for c in cases for x in json.loads((A/'probe_counts'/(c+'.json')).read_text())]
 ref={o:[data[c]['organs'][o]['reference'] for c in cases] for o in ORGS};sample={o:[data[c]['organs'][o]['sampled_reference'] for c in cases] for o in ORGS}
 results=dict(scope='EXPLORATORY AMOS DEVELOPMENT; native patient-pooled metrics',bootstrap=dict(seed=SEED,resamples=10000,confidence=.99),reference={o:aggregate(ref[o]) for o in ORGS},part0={},oracle={},cleanup={},probes={},failure=[],figures=[],inputs={})
 # Verify historical result files against their result manifests before reuse.
 for round_,name in [('round18','RESULTS_SAMPLED.json'),('round19','ALL_SLICE_RESULTS.json')]:
  p=R/'audit'/round_/name;m=json.loads((p.parent/'RESULT_MANIFEST.json').read_text());assert sha(p)==m['files'][name];results['inputs'][str(p)]=sha(p)
 results['part0']['all_slice_liver_R19_minus_R16']=contrast(ref['liver'],[data[c]['organs']['liver']['round16'] for c in cases])
 r18=json.loads((R/'audit/round18/RESULTS_SAMPLED.json').read_text())['per_case'];choices=json.loads((R/'audit/round19/TEACHER_CHOICES.json').read_text())['choices'];sample19={o:[] for o in ORGS}
 for c in cases:
  fid=data[c]['fold'];sel=choices[str(fid)]['configuration'];p=Path.home()/f'stego_scratch/round19/stageB_v2/counts/fold_{fid}'/(c+'.json');d=json.loads(p.read_text());results['inputs'][str(p)]=sha(p)
  ledger(action='derived_scoring_counts_read',case=c,path=str(p),scope='every-third',purpose='Part0 paired historical comparison',TEST=0,MRI=0)
  for oi,o in enumerate(ORGS):
   choice=sel['organs'][o];co=d['candidates'][choice['candidate']]['counts'][oi][choice['threshold_index']][:3];sample19[o].append(met(co))
 for o in ORGS:
  old=[next(x for x in r18 if x['case']==c and x['organ']==o and x['arm']=='D1-shift') for c in cases];results['part0']['sampled_'+o+'_R19_minus_R18']=contrast(sample19[o],old)
  results['part0']['sampled_'+o+'_R19']=aggregate(sample19[o]);results['part0']['sampled_'+o+'_R18']=aggregate(old)
  results['oracle'][o]={str(m):dict(summary=aggregate([data[c]['organs'][o]['oracle'][str(m)] for c in cases]),vs_reference=contrast([data[c]['organs'][o]['oracle'][str(m)] for c in cases],ref[o])) for m in [0,2]}
 allgrid=[];percase=[];foldrows=[];selection=[]
 for o in ORGS:
  names=sorted(data[cases[0]]['organs'][o]['candidates'])
  for name in names:
   vals=[data[c]['organs'][o]['candidates'][name] for c in cases];allgrid.append(dict(organ=o,setting=name,scope='all-slice; all-DEV descriptive, not selected on heldout',**aggregate(vals)))
  for arm in ['B1','B2','B3']:
   selected={};foldsels=[]
   for fid in range(5):
    held=FOLDS[str(fid)];train=sorted(DEV-set(held));allowed=[x for x in names if x.split('_')[0]==arm]
    def tie(n):
     if n=='B1':return (0,0,0)
     p=n.split('_');return (float(p[2]),0 if p[1]=='soft' else 1,int(p[3]) if len(p)>3 else 0)
    means={n:float(np.mean([data[c]['organs'][o]['candidates'][n]['iou'] for c in train])) for n in allowed};best=min(allowed,key=lambda n:(-means[n],*tie(n)));p=best.split('_');edge=(len(p)>2 and float(p[2]) in [.5,.9]) or (len(p)>3 and int(p[3]) in [0,2])
    fs=dict(organ=o,arm=arm,fold=fid,setting=best,edge=edge,training_cases=train,heldout_cases=held,training_means=means);foldsels.append(fs);selection.append(fs)
    vals=[]
    for c in held:
     selected[c]=data[c]['organs'][o]['candidates'][best];vals.append(selected[c]);percase.append(dict(case=c,fold=fid,organ=o,arm=arm,setting=best,scope='all-slice',**selected[c]))
    foldrows.append(dict(arm=arm,organ=o,fold=fid,setting=best,**aggregate(vals)))
   vals=[selected[c] for c in cases];ct=contrast(vals,ref[o]);results['cleanup'][arm+'_'+o]=dict(summary=aggregate(vals),delta=ct,selections=foldsels,liver_retention=ct['iou']['delta']>=-.5 if o=='liver' else None)
 results['cleanup_criterion_checks']={}
 for arm in ['B1','B2','B3']:
  sp=results['cleanup'][arm+'_spleen']['delta']['iou'];lv=results['cleanup'][arm+'_liver']['delta']['iou']
  results['cleanup_criterion_checks'][arm]=dict(spleen_gain_at_least3=sp['delta']>=3,spleen_CI_lower_positive=sp['CI99'][0]>0,spleen_improved_at_least80=sp['improved']>=80,liver_retained=lv['delta']>=-.5)
 for kind in ['base','roi']:
  rd={}
  for o in ORGS:
   vals=[next(x for x in probes if x['case']==c and x['kind']==kind and x['organ']==o) for c in cases];ct=contrast(vals,sample[o]);rd[o]=dict(summary=aggregate(vals),teacher_summary=aggregate(sample[o]),delta=ct,teacher_agreement_mean=float(np.mean([x['teacher_agreement']['iou'] for x in vals]))*100)
   for fid in range(5):foldrows.append(dict(arm='probe_'+kind,organ=o,fold=fid,**aggregate([x for x in vals if x['fold']==fid])))
   percase.extend(dict(arm='probe_'+kind,scope='every-third',**x) for x in vals)
  sp=rd['spleen']['delta']['iou'];lv=rd['liver']['delta']['iou'];rd['passes']=sp['delta']>=3 and sp['CI99'][0]>0 and sp['improved']>=80 and lv['delta']>=-.5;results['probes'][kind]=rd
 for c in cases:
  for o in ORGS:
   d=data[c]['organs'][o]
   if 'failure' in d:results['failure'].append(dict(case=c,organ=o,iou=d['reference']['iou'],**d['failure']))
  if 'figure' in data[c]:results['figures'].append(data[c]['figure'])
 for row in results['failure']:
  row['FP_overlap_shares']={k:v/row['FP'] if row['FP'] else 0. for k,v in row['FP_overlap'].items() if isinstance(v,int)}
 results['failure_summary']={o:dict(n=sum(x['organ']==o for x in results['failure']),FP_dominated=sum(x['organ']==o and x['dominance']=='FP' for x in results['failure']),absent=sum(x['organ']==o and x['absent'] for x in results['failure']),volume_mm3_quartiles=np.quantile([x['GT_mm3'] for x in results['failure'] if x['organ']==o],[.25,.5,.75]).tolist()) for o in ORGS}
 results['teacher_settings']={f:ch['configuration'] for f,ch in choices.items()}
 results['teacher_settings_identical']=len({json.dumps({'scale':ch['configuration']['scale'],'thresholds':{o:ch['configuration']['organs'][o]['threshold'] for o in ORGS}},sort_keys=True) for ch in choices.values()})==1
 results['probe_optimization']=[json.loads(p.read_text()) for p in sorted((S/'probe_models').glob('*.json')) if not p.name.endswith('.seal.json')]
 assert len(results['probe_optimization'])==20 and all(x['converged'] for x in results['probe_optimization'])
 dump(A/'CLEANUP_SELECTIONS.json',selection);(A/'CLEANUP_SELECTIONS.sha256').write_text(sha(A/'CLEANUP_SELECTIONS.json')+'\n')
 csvwrite(A/'PER_CASE.csv',percase);csvwrite(A/'PER_FOLD.csv',foldrows);csvwrite(A/'ALL_CLEANUP_SETTINGS.csv',allgrid);csvwrite(A/'FAILURE_ANATOMY.csv',results['failure']);dump(A/'RESULTS.json',results)
 access=[json.loads(x) for x in (A/'LABEL_ACCESS.jsonl').read_text().splitlines()];ledgerinfo=dict(StageA_ground_truth_opens=0,probe_fit_GT_opens=0,probe_threshold_selection_GT_opens=0,DEV_archive_label_opens=sum(x['action']=='label_member_open' for x in access),DEV_derived_label_opens=sum(x['action']=='derived_label_open' for x in access),DEV_derived_counts_reads=sum(x['action']=='derived_scoring_counts_read' for x in access),unique_DEV_cases=len({x['case'] for x in access}),TEST=0,MRI=0,details='LABEL_ACCESS.jsonl');assert all(x['case'] in DEV for x in access);dump(A/'LABEL_USE_LEDGER.json',ledgerinfo)
 lines=['# Round 20 — EXPLORATORY AMOS DEVELOPMENT','', 'Label-free inference with label-assisted development choices. Native-frame patient-pooled IoU/Dice, mean ± sample SD across 128 DEV cases. No TEST or MRI data, no neural training, no pipeline changes. Every table states its slice scope. All differences are IoU percentage points; paired patient bootstrap uses 10,000 resamples, seed 20261112 and 99% intervals. These exploratory intervals do not correct for repeated development or multiple comparisons.','', '## All-slice cleanup (held-out fold scores)','',table(['Arm','Organ','IoU ± SD','Dice ± SD','Δ vs R19 [99% CI]','Improved /128','Liver retention'],[[arm,o,fmt(d['summary']['iou']),fmt(d['summary']['dice']),delta(d['delta']['iou']),d['delta']['iou']['improved'],d['liver_retention']] for key,d in results['cleanup'].items() for arm,o in [key.split('_',1)]]),'',table(['Reference','Organ','IoU ± SD','Dice ± SD'],[['Round19',o,fmt(aggregate(ref[o])['iou']),fmt(aggregate(ref[o])['dice'])] for o in ORGS]),'', 'B1: largest 26-connected component. B2: evidence gating then B1. B3: B2 then 3D closing. Settings selected separately per organ on outer-training cases only. Full settings, per-case and per-fold values are in ALL_CLEANUP_SETTINGS.csv, PER_CASE.csv, PER_FOLD.csv and CLEANUP_SELECTIONS.json. Lower r, max-soft evidence, then smaller radius break ties. Edge settings are flagged, never extended.','',table(['Arm','Organ','Fold','Selected','Edge'],[[s['arm'],s['organ'],s['fold'],s['setting'],s['edge']] for s in selection]),'',table(['Arm/organ','FP on empty GT slices','Empty GT slices with FP','Outside-z FP / all FP'],[[key,d['summary']['empty_gt_fp_pixels'],d['summary']['empty_gt_fp_slices'],f"{d['summary']['outside_range_fp']}/{d['summary']['FP']}"] for key,d in results['cleanup'].items()]),'', '## Part 0 — completed paired comparisons','',table(['Scope / contrast','IoU Δ [99% CI]','Dice Δ [99% CI]'],[[k,delta(v['iou']),delta(v['dice'])] for k,v in results['part0'].items() if 'minus' in k]),'', 'Sampled comparison uses Round19 saved selection-scope counts, not a substitution of all-slice metrics. Historical counts are logged as derived-label reads. All-slice Round16 liver was rescored against the same DEV labels, after verifying its mask hashes.','', '## Part A — oracle z-gating, all slices (NOT deployable)','',table(['Organ','GT range margin','IoU ± SD','Dice ± SD','Δ vs R19 [99% CI]'],[[o,m,fmt(d['summary']['iou']),fmt(d['summary']['dice']),delta(d['vs_reference']['iou'])] for o,dd in results['oracle'].items() for m,d in dd.items()]),'', '## Part D — pseudo-label logistic probes, every third slice','',table(['Frame','Organ','Probe IoU ± SD','Dice ± SD','Teacher IoU ± SD','Δ [99% CI]','Improved /128','Teacher agreement IoU'],[[k,o,fmt(d['summary']['iou']),fmt(d['summary']['dice']),fmt(d['teacher_summary']['iou']),delta(d['delta']['iou']),d['delta']['iou']['improved'],f"{d['teacher_agreement_mean']:.2f}"] for k,dd in results['probes'].items() for o,d in dd.items() if o in ORGS]),'',table(['Frame','Declared pass'],[[k,v['passes']] for k,v in results['probes'].items()]),'', 'Fit targets were only Round19 pseudo-masks; threshold selection maximized agreement with those masks on training cases. Ground truth was used only for held-out scoring. Frozen B12 caches were hash-verified; L2 logistic C=1 and fixed optimization settings were used. Models, iterations, threshold selections and prediction hashes are retained. No all-slice probe inference or deployment was performed.','',f"Teacher settings identical across folds: {results['teacher_settings_identical']}. Teachers are label-free in fitting but not in development: their scale/thresholds used DEV labels. Additionally, a training case’s stored OOF teacher may have been calibrated using the current probe fold’s held-out labels. This inherited cross-fold calibration dependence means these probe estimates are exploratory, not a fully independent nested test.",'', 'Round17 supervised spleen ceilings (every-third scope) were approximately 67.8% whole-frame and 72.5% ROI; they used GT for fitting and are descriptive diagnostic context, not competing deployable methods.','', '## Part C — failure anatomy, all slices','',table(['Case','Organ','IoU','Dominant error','FP share','GT mm³','Out-of-range FP','In-range FP','In-range FN'],[[x['case'],x['organ'],f"{100*x['iou']:.2f}",x['dominance'],f"{100*x['FP_share']:.1f}%",f"{x['GT_mm3']:.1f}",x['FP_outside_z'],x['FP_in_range'],x['FN_in_range']] for x in results['failure']]),'', 'The fixed cases were the 20 spleen cases below 40 IoU and the five worst liver cases. No exclusions. Detailed FP overlap with stomach, left kidney, pancreas and other classes is in FAILURE_ANATOMY.csv. AMOS has no colon class, so colon-specific overlap is UNVERIFIED. Volumes are reported numerically; no post-hoc tiny-volume cutoff was introduced.','']
 lines.extend([f"[Eight-case contact sheet]({A/'figures/CONTACT_SHEET.png'})",''])
 for fig in results['figures']:lines.extend([f"![Diagnostic spleen overlays]({fig['path']})",''])
 lines.extend(['## Label-use ledger','',table(['Item','Count'],[[k,v] for k,v in ledgerinfo.items()]),'', '## Runtime, seals and limitations','',f"Round19 teacher manifest: `0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58`. Cleanup manifest: `{sha(A/'CLEANUP_MANIFEST.json')}`. Probe manifest: `{sha(A/'PROBE_MANIFEST.json')}`. Final manifest hash is recorded in MANIFEST.sha256 (REPORT.md is included in that manifest, avoiding a self-referential hash).",'', 'Runtime measurements and projections: CLEANUP_TIMING.json, PROBE_TIMING.json, PROBE_READOUT_TIMING.json, SCORING_TIMING.json. FREE_SPACE.jsonl records checks before units and writes; the stop floor was 15 GiB.','', 'UNVERIFIED: true patient identity beyond metadata grouping; external generalization; causal anatomical interpretation of error associations; colon-specific FP overlap (no annotation ID). Spleen/liver volume is based on header geometry, not independently measured. The inherited teacher-calibration dependence prevents a claim of fully nested independent probe performance. No method or frozen setting was adopted in this round.','', 'All per-case outputs and hash-bound artifacts remain available. Stop here; any further inference, deployment or training needs a new instruction.'])
 probe_pass=[k for k,v in results['probes'].items() if v['passes']]
 lines[2:2]=['Declared pseudo-label probe outcome: '+(', '.join(probe_pass)+' passes; approval is required before any follow-up.' if probe_pass else 'neither frame passes. No all-slice probe inference, deployment or neural training was started.'),'', 'For completeness, the same numerical conditions are also tabulated for the cleanup families below; this does not select or adopt a pipeline.', '', table(['Cleanup','Spleen gain ≥3','CI lower >0','Improved ≥80','Liver retained'],[[k,*v.values()] for k,v in results['cleanup_criterion_checks'].items()]),'']
 lines.extend(['','## Recorded teacher calibration (label-assisted)','',table(['Fold','Shared scale','Liver threshold','Spleen threshold'],[[f,ch['configuration']['scale'],ch['configuration']['organs']['liver']['threshold'],ch['configuration']['organs']['spleen']['threshold']] for f,ch in choices.items()]),'', 'Failure-volume descriptive summary (fixed failure subsets only):','',table(['Organ','Cases','FP-dominated','Absent GT','GT volume Q1 / median / Q3 (mm³)'],[[o,v['n'],v['FP_dominated'],v['absent'],' / '.join(f'{x:.1f}' for x in v['volume_mm3_quartiles'])] for o,v in results['failure_summary'].items()]),'', 'ROI probe predictions are zero outside the fixed patient-left/posterior ROI. Its liver retention result includes that geometric restriction; it is not a whole-liver feature ceiling. No substitution of the whole-frame liver result into the ROI arm was made.'])
 lines.extend(['','## Probe optimization checks (pseudo-labels only)','',table(['Frame','Fold','Organ','Fitting patches','Iterations','Converged','Fit seconds'],[[x['kind'],x['fold'],x['organ'],x['n'],x['n_iter'][0],x['converged'],f"{x['fit_seconds']:.2f}"] for x in results['probe_optimization']])])
 (A/'REPORT.md').write_text('\n'.join(lines)+'\n')
 scratch_hashes={}
 for i,p in enumerate(sorted(S.rglob('*'))):
  if i%100==0:gate('final scratch hashes '+str(i))
  if p.is_file():
   assert not p.name.endswith('.partial'),'Unsealed partial output: '+str(p)
   scratch_hashes[str(p.relative_to(S))]=sha(p)
 dump(A/'SCRATCH_MANIFEST.json',dict(root=str(S),files=scratch_hashes))
 dump(A/'FREE_SPACE_FINAL.json',[json.loads(x) for x in (A/'FREE_SPACE.jsonl').read_text().splitlines()])
 files={str(p.relative_to(A)):sha(p) for p in sorted(A.rglob('*')) if p.is_file() and p.name not in ['MANIFEST.json','MANIFEST.sha256','FREE_SPACE.jsonl'] and p.suffix!='.log' and '__pycache__' not in str(p)}
 dump(A/'MANIFEST.json',dict(files=files,declaration_sha256=sha(A/'DECLARED.md'),cleanup_manifest_sha256=sha(A/'CLEANUP_MANIFEST.json'),probe_manifest_sha256=sha(A/'PROBE_MANIFEST.json'),labels=ledgerinfo,scratch=str(S)));mh=sha(A/'MANIFEST.json');(A/'MANIFEST.sha256').write_text(mh+'\n');print('ROUND20_SEALED',mh,flush=True)
if __name__=='__main__':run()
