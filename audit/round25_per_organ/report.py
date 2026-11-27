from verify import *
import numpy as np,pandas as pd
gate()
def markdown(df):
 cols=list(df.columns)
 def fmt(v):
  return f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)
 return '\n'.join(['| '+' | '.join(cols)+' |','|'+'---|'*len(cols),*['| '+' | '.join(map(fmt,r))+' |' for r in df.itertuples(index=False,name=None)]])
def table(name,df):
 gate();df.to_csv(out/(name+'.csv'),index=False);return markdown(df)
for folder,manifest,filename in [('round16/stageB_v2','STAGEB_RESULT_MANIFEST','RESULTS.json'),('round20','MANIFEST','PER_CASE.csv'),('round17','MANIFEST','REPORT.md')]:
 path=root/'audit'/folder;mp=path/(manifest+'.json');check(mp,local(mp.with_suffix('.sha256')).read_text().split()[0]);files=read(mp)['files'];fp=path/filename;check(fp,files.get(str(fp),files.get(filename)))
r24=pd.read_csv(B/'PER_CASE_ALL_SLICES.csv')
selrec=pd.DataFrame(read(out/'SELECTION.json'))
roi=pd.read_json(out/'roi_overlap.jsonl',lines=True)
cases=sorted(roi.case)
assert len(set(cases))==len(cases)==128
data=r24[(r24.batch==0)]
organrows=[]
for d in selrec.itertuples():
 gate()
 v=data[(data.fold==d.fold)&(data.arm==d.arm)&(data.organ==d.organ)&(data.K==d.K)&(data.method=='L3')].copy()
 assert len(v)==len(side(B/'selections'/f'fold_{d.fold}.json')['heldout_cases'])
 v['threshold']=d.threshold
 organrows.append(v)
primary=pd.concat(organrows).sort_values(['organ','case'])
table('PER_CASE',primary)
table('ROI_OVERLAP',roi)
t=table('CHOICES',selrec[['fold','organ','arm','K','threshold','K_edge','threshold_edge']])
joint=data[data.selected]
def partA():
 v=joint[joint.method.isin(['L1','L2_N_dense','L3'])].pivot_table(index=['fold','arm','K','organ'],columns='method',values='iou')*100
 v['L1 minus L2']=v.L1-v.L2_N_dense
 return v.reset_index()
a=table('ROUND24_JOINT',partA())
traj=pd.read_csv(B/'TRAJECTORIES.csv');raw=traj[(traj.readout=='L1')&(traj.batch!='selected')].copy()
hd=raw.pivot(index=['arm','batch','K'],columns='organ',values='head_off_iou_delta').reset_index()
hd['batch']=hd.batch.astype(int)
hd=hd.pivot(index=['batch','K'],columns='arm',values=['liver','spleen']).sort_index()
hd.columns=[' '.join(x) for x in hd.columns]
heads=table('HEAD_DELTAS',hd.reset_index())
r16={r['case_id']:r['results']['selected'] for r in read(root/'audit/round16/stageB_v2/RESULTS.json')['patient_results']}
r20=pd.read_csv(root/'audit/round20/PER_CASE.csv')
idx=np.random.default_rng(20261112).integers(0,128,(10000,128))
def summarize(v):
 return dict(cases=len(v),IoU=100*v.iou.mean(),IoU_SD=100*v.iou.std(),Dice=100*v.dice.mean(),Dice_SD=100*v.dice.std(),empty_FP=int(v.empty_slice_fp.sum()),empty_FP_slices=int(v.empty_slices_with_fp.sum()))
summ=[];folds=[];deltas=[];sub=[]
for org,v in primary.groupby('organ'):
 v=v.set_index('case').loc[cases];summ.append(dict(organ=org,**summarize(v)))
 for f,g in v.groupby('fold'):folds.append(dict(organ=org,fold=f,**summarize(g)))
 for ref in ('Round16','Round20 B1','Round24 W','Round24 R'):
  row=dict(organ=org,reference=ref)
  for metric in ('iou','dice'):
   if ref=='Round16':y=np.array([r16[c][org][metric] for c in cases])
   elif ref=='Round20 B1':y=r20[(r20.arm=='B1')&(r20.scope=='all-slice')&(r20.organ==org)].set_index('case').loc[cases,metric].to_numpy()
   else:y=joint[(joint.arm==ref[-1])&(joint.method=='L3')&(joint.organ==org)].set_index('case').loc[cases,metric].to_numpy()
   diff=100*(v[metric].to_numpy()-y);lo,hi=np.quantile(diff[idx].mean(axis=1),[.005,.995])
   row.update({metric+'_delta':diff.mean(),metric+'_low':lo,metric+'_high':hi})
  deltas.append(row)
for method in ['N1','N2','N3']:
 hard=[];full=[]
 for d in selrec[selrec.organ=='liver'].itertuples():
  v=data[(data.arm=='W')&(data.K==d.K)&(data.fold==d.fold)&(data.organ=='liver')]
  hard.append(v[v.method=='L2_'+method])
  if d.names[method]==d.names['N_dense']:full.append(v[v.method=='L3'])
  elif d.names[method] is None:full.append(v[v.method=='L2_'+method]) # all-zero
 sub.append(dict(name=method,scope='hard L2',**summarize(pd.concat(hard))))
 if len(full)==5:sub.append(dict(name=method,scope='F1+B1',**summarize(pd.concat(full))))
summary=table('PRIMARY',pd.DataFrame(summ));perfold=table('FOLDS',pd.DataFrame(folds))
comp=table('PAIRED',pd.DataFrame(deltas));secondary=table('SECONDARY_LIVER',pd.DataFrame(sub))
worst=table('WORST5',primary.sort_values('iou').groupby('organ').head(5).assign(IoU=lambda v:v.iou*100)[['organ','case','fold','IoU']])
below=primary[primary.iou<.4][['case','organ','fold','iou']];table('BELOW40',below)
bridge=traj[(traj.arm=='R')&(traj.batch=='0')&(traj.organ=='spleen')&(traj.K.isin(['32','48']))&(traj.readout.isin(['L1','L2_N_dense','L3']))][['K','readout','iou']]
br=table('ROI_BRIDGE',bridge)
ledger=[json.loads(l) for l in (out/'MEMBER_OPENS.jsonl').read_text().splitlines()]
assert len(ledger)==128 and sorted(x['case'] for x in ledger)==cases
assert all(x['role']=='heldout_scoring' for x in ledger)
save('LABEL_USE_LEDGER.json',dict(actual_DEV_label_member_opens=len(ledger),DEV_label_purpose='ROI coverage diagnostic only',TEST=0,MRI=0,selection_new_label_opens=0,events=ledger))
rr=roi.outside_fraction.dropna()*100
text=f"""# Round 25 per-organ AMOS CT development results

All scoring tables cover all native slices, 128 cases, five out-of-fold groups; means weight cases equally after pooling pixels within case. Scores and differences are percentages and percentage points. Selection used every third slice on the other folds. No head, new fits, prompts changes or new inference. N-dense names clusters using frozen prompt scores, and organ-specific threshold selection used other development cases' labels.

## Independent W liver and R spleen

{summary}

## Organ-specific selections (training scope every third slice)

{t}

All 420 training-fold grid scores were stored. All 256 primary case/organ outputs already had matching held-out L3 scores. Both masks are retained independently. Of {roi.all_slices.sum():,} native slices, the predictions collectively share {roi.overlap_voxels.sum():,} voxels across {(roi.overlap_voxels>0).sum()} cases. See ROI_OVERLAP.csv for each case.

## Paired contrasts

99% paired patient bootstrap, 10,000 draws, seed 20261112. Bounds apply to paired differences. Identical spleen selection to Round 24 R yields an exact zero contrast.

{comp}

## Per-fold results

{perfold}

## Secondary liver naming

{secondary}

N1/N2/N3 hard scores use the same W/K selections. N2 agrees with N-dense throughout. N3 agrees except fold 3, where it abstains. The N3 full-chain row includes empty masks there. The differing N1 hard winner in fold 3 is reported at L2.

## Worst five per organ

{worst}

All cases below 40% IoU are in BELOW40.csv ({len(below)} organ/case rows). PER_CASE.csv includes all case scores and empty-ground-truth-slice false positives.

## Original joint Round 24 selections

{a}

## Why the ROI result exceeds the Round 17 hard-cluster result

Round 17 S0d reported 37.58% for K=32: hard nearest assignments, training-label subset, native nearest inversion, every third slice, no F1 or 3D cleanup. Its grid was 8/16/24/32. Round 24 used 16/32/48, chose 48 in every ROI fold, then scored every slice. L3 uses soft distance-based probabilities and N-dense, native inverse resize, guided filter and morphology at a fold-selected threshold, and the largest 3D component. L1 is a ceiling for the hard subset rule only. The stored Round 24 batch-zero bridge below measures the relevant K=32 ceiling under its settings without a new fit.

{br}

K, centres, slice scope and readout differ across rounds. Only within-K differences in the bridge use the same assignments and cases; the individual contributions of thresholding, smoothing and 3D cleanup are unmeasured.

## Anatomical ROI diagnostic

After canonical axial orientation, increasing x goes toward patient-left (image-right); increasing y goes posteriorly. The body comes from native HU > -500, disk-radius-5 opening, largest 4-connected region and hole fill. The rectangle spans x=0.45–1 and y=0.30–1 of its bounding box, floor lower bounds, exclusive upper bounds. Empty-body fallback uses the full frame. The rectangle is resized to 448 square. We used the stored slice rectangles with verified canonical DEV labels. Across {len(rr)} spleen-present cases, median outside fraction {rr.median():.3f}%, quartiles {rr.quantile(.25):.3f}% and {rr.quantile(.75):.3f}%, maximum {rr.max():.3f}% ({roi.loc[roi.outside_fraction.idxmax(),'case']}); pooled outside {100*roi.outside_voxels.sum()/roi.spleen_voxels.sum():.3f}%. Zero-denominator fractions are undefined. ROI_OVERLAP.csv lists every case.

## Trained head minus batch zero, L1 IoU points

{heads}

No trained snapshot was selected in any fold. The whole-frame arm showed up to +2.24 matched spleen L1 points in an individual comparison, below the +10 diagnostic. The spleen-region arm was negative throughout the trained snapshots. Single seed.

## Integrity, runtime and label use

The original v2 reference was corrected to v3 before analysis. VERIFIED.json records the Stage A, held-out and report seal hashes. Rechecked 23,040 hard and 23,040 soft maps plus their receipts, naming and selection records, 4,608 all-slice outputs, 128 score records and 256 teacher exports. Projection 1–4 hours, cap 24 hours. Actual elapsed {(time.time()-(out/'DECLARED.md').stat().st_mtime)/60:.1f} min, scratch free {shutil.disk_usage(scratch).free/2**30:.2f} GiB at report. No training, extraction, new K-means fits, or mask arbitration. Actual label opens: 128 DEV, zero TEST and MRI; each DEV label opened once solely to count spleen voxels outside its ROI. MEMBER_OPENS.jsonl lists physical archive member opens; LABEL_ACCESS_STAGEB.jsonl records decoded headers and hashes. Reused scores and selection use historical DEV labels.

UNVERIFIED: locked-test and external generalization, alternate seeds, and performance after overlap resolution. No mechanism-specific causal attribution between rounds. See MANIFEST.sha256 for the digest of MANIFEST.json, which includes this report.
"""
(out/'REPORT.md').write_text(text)
save('MANIFEST.json',{p.name:h(p) for p in sorted(out.iterdir()) if p.is_file() and not p.name.startswith('MANIFEST')})
(out/'MANIFEST.sha256').write_text(h(out/'MANIFEST.json')+'  MANIFEST.json\n')
print(summary,comp,br,sep='\n')
