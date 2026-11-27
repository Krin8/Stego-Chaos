from fixed_readout import *
import pandas as pd,itertools
from fixed_score import artifacts
gate('final report')
def verified(folder,file,stem):
 p=root/'audit'/folder;m=p/(stem+'.json');check(m,(p/(stem+'.sha256')).read_text().split()[0])
 h=read(m);h=h.get('files',h);q=p/file;check(q,h.get(file,h.get(str(q))));return q
def render(df):
 fmt=lambda x:f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x)
 return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'---|'*len(df.columns),*['| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None)]])
def table(name,rows):
 d=pd.DataFrame(rows);d.to_csv(out/(name+'.csv'),index=False);return render(d)
ids=sorted(sel.DEV)
dec=checked(out/'FROZEN_CONFIGURATION.json');k=dec['K'];th=dec['thresholds']
procedures=pd.read_csv(out/'PROCEDURES.csv');fixedgrid=pd.read_csv(out/'THRESHOLD_GRID.csv')
final=fixedgrid[fixedgrid.apply(lambda r:r.threshold==th[r.organ],axis=1)]
sums=table('PROCEDURE_SUMMARY',procedures.groupby(['K','method','organ']).agg(cases=('iou','count'),IoU=('iou',lambda x:100*x.mean()),Dice=('dice',lambda x:100*x.mean())).reset_index())
fix=table('FROZEN_SUMMARY',final.groupby('organ').agg(cases=('iou','size'),threshold=('threshold','first'),IoU=('iou',lambda x:100*x.mean()),Dice=('dice',lambda x:100*x.mean())).reset_index())
fold=table('FROZEN_FOLDS',final.groupby(['fold','organ']).agg(cases=('iou','size'),IoU=('iou',lambda x:100*x.mean()),Dice=('dice',lambda x:100*x.mean())).reset_index())
p25=pd.read_csv(verified('round25_per_organ','PER_CASE.csv','MANIFEST'))
b20=pd.read_csv(verified('round20','PER_CASE.csv','MANIFEST')).query("arm=='B1' and scope=='all-slice'")
r16=read(verified('round16/stageB_v2','RESULTS.json','STAGEB_RESULT_MANIFEST'))
l16=pd.DataFrame([dict(case=r['case_id'],organ='liver',**r['results']['selected']['liver']) for r in r16['patient_results']])
idx=np.random.default_rng(20261112).integers(0,128,(10000,128))
def compare(a,b,organ,contrast):
 a=a.query('organ==@organ').set_index('case').loc[ids];b=b.query('organ==@organ').set_index('case').loc[ids];r=dict(organ=organ,contrast=contrast)
 assert len(a)==len(b)==128
 for met in ('iou','dice'):
  diff=100*(a[met]-b[met]).to_numpy();lo,hi=np.quantile(diff[idx].mean(axis=1),[.005,.995]);r.update({met+'_diff':diff.mean(),met+'_low':lo,met+'_high':hi})
 return r
proc=procedures[procedures.method=='procedure L3'];kproc=proc[proc.K==k];kp48=proc[proc.K==48]
foldproc=table('PROCEDURE_FOLDS_AT_KSTAR',kproc.groupby(['fold','organ']).agg(cases=('iou','size'),threshold=('threshold','first'),IoU=('iou',lambda x:100*x.mean()),Dice=('dice',lambda x:100*x.mean())).reset_index())
ci=[]
for org in ('liver','spleen'):
 for candidate in grid:
  ci.append(compare(proc[proc.K==candidate],kp48,org,'procedure K'+str(candidate)+' minus K48'))
 for name,data in [('procedure K*',kproc),('frozen',final)]:
  for ref,b in [('R25 per-organ',p25),('R20 B1',b20),('procedure K48',kp48)]:
   ci.append(compare(data,b,org,name+' minus '+ref))
for (an,a),(bn,b) in itertools.combinations([('R16',l16),('R25 W',p25),('R20 B1',b20)],2):ci.append(compare(a,b,'liver',an+' minus '+bn))
cit=table('PAIRED',ci)
sp=final[final.organ=='spleen'];ss=sp.iou.mean()*100
assembly=table('ASSEMBLY',[dict(liver=ln,spleen=sn,liver_IoU=100*d.query("organ=='liver'").iou.mean(),spleen_IoU=sv) for ln,d,sn,sv in [('Round16 K-means',l16,'Round26 spleen',ss),('Round25 W',p25,'Round25 spleen',100*p25.query("organ=='spleen'").iou.mean()),('R20 B1',b20,'Round26 spleen',ss)]])
w=table('WORST5',sp.nsmallest(5,'iou')[['case','fold','iou','dice']].assign(iou=lambda v:100*v.iou,dice=lambda v:100*v.dice))
below=sp[sp.iou<.4];table('BELOW40',below)
errors={c:checked(out/'anatomy'/(c+'.json')) for c in ids}
bands_table=table('BOUNDARY_ERRORS',[dict(error=t,**{s:sum(v[t][s] for v in errors.values()) for s in ('0_to_3mm','over3_to_6mm','over6mm','total')}) for t in ('FP','FN')])
e=errors['amos_0085']
events=[]
for a in [out,out/'procedure_scoring',out/'fixed_scoring',out/'anatomy']:
 for line in (a/'MEMBER_OPENS.jsonl').read_text().splitlines():
  event=json.loads(line);assert event['case'] in sel.DEV and event['case'] not in sel.TEST;events.append(dict(stage=a.name,**event))
save(out/'LABEL_USE_LEDGER.json',dict(DEV_label_member_opens=len(events),TEST_opens=0,MRI_opens=0,actual_member_opens=events))
edges=table('PROCEDURE_THRESHOLDS',[dict(fold=f,organ=o,K=kk,threshold=(v:=checked(out/f'procedure_{a}_{f}.json')['choices'][str(kk)]['threshold_selected']),edge=v in (.1,.5)) for f in range(5) for a,o in [('W','liver'),('R','spleen')] for kk in grid])
(out/'REPORT.md').write_text(f"""# Round 26 | shared-K, head-off AMOS development

The selected common **K is {k}**. The final liver threshold is **{th['liver']}** and spleen threshold is **{th['spleen']}**. All scores below cover 128 AMOS development cases, every native axial slice, five outer folds. Cases have equal weight after pooling voxels within case. The frozen configuration is optimistic: the same development labels selected K and both common thresholds and scored that configuration. Locked TEST was never opened.

## Per-K procedures and spleen diagnostics
{sums}

F1 thresholds were selected on outer-training cases (every third slice). L1 assigns a training-selected subset; hard N-dense names one cluster; L3 applies soft cluster membership, native F1, then B1. PROCEDURE_THRESHOLDS.csv records all 40 thresholds and edge flags. Fold procedures at fixed K are the out-of-fold comparison. Selecting the winning row adds development selection bias. All ten K48 centre comparisons and all 1280 hard maps passed bitwise parity.

## Frozen configuration and folds
{fix}

{fold}

Fold-calibrated procedure at the same K*:

{foldproc}

K edge: {dec['K_edge']}. {'The upper optimum is not bracketed. The grid ends at 96.' if k==96 else 'K* is at the lower edge.' if k==32 else 'K* is interior to the grid.'} Threshold edge flags: {dec['threshold_edges']}. All seven common operating points per organ are recorded in THRESHOLD_GRID.csv.

## Cost of a common K and paired liver comparisons
{cit}

Signed differences are first method minus second, in percentage points, with paired 99% percentile intervals from 10000 resamples of the same cases, seed 20261112. The comparisons with R20 include the change in pipeline as well as K. Freeze-selection uncertainty is outside these descriptive intervals.

## Prior-round assemblies (comparisons only)
{assembly}

| Setting | R16 liver | R25 W liver |
|---|---|---|
| K and selection | 8/12/16, joint organ criterion | 16/32/48, liver-only training L1 |
| HU window | −150 to 250 fixed by amendment | same |
| Naming | N3 agreement | N-dense cluster name |
| F1 threshold | outer-training selection | outer-training selection |
| Scope and cleanup | whole-frame, all-slice OOF, sealed F1 | whole-frame, all-slice OOF, F1 plus largest 3D component |

These jointly changing settings preclude a single-factor explanation of the liver difference.

## Fixed-configuration spleen errors
{w}

Cases below 40% IoU ({len(below)}): {', '.join(below.case) or 'none'}. Empty-reference slices received {int(sp.empty_slice_fp.sum()):,} false-positive pixels across {int(sp.empty_slices_with_fp.sum()):,} affected slices. amos_0085 had {e['outside_roi']:,} of {e['gt_voxels']:,} spleen voxels outside the ROI ({100*e['outside_roi']/e['gt_voxels']:.3f}%).

{bands_table}

Bands use native spacing and the 6-connected reference voxel contour. FN beyond 6 mm are interior and FP beyond 6 mm are outside. Individual case counts are retained under anatomy/.

## Specification for a future refit
If separately authorized, fit whole-frame and ROI K-means separately at the single K={k} on the 128 development images using the same body-patch sampling, seed 20261111 and imported Lloyd/temperature procedure; name whole-frame liver and ROI spleen with frozen N-dense as above and use the fixed thresholds {th['liver']} and {th['spleen']}, respectively, with sealed F1/B1. No all-128 fit was performed.

## Integrity and unverified items
Actual DEV label-member opens: {len(events)}. LABEL_USE_LEDGER.json lists cases, folds, stage and role. TEST features, TEST labels, and MRI opens were zero. External generalization, the impact of selecting K and thresholds on an independent cohort, and mechanisms behind the historical liver difference are unverified. MANIFEST.sha256 contains the integrity digest for MANIFEST.json.
""")
files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('MANIFEST.json','MANIFEST.sha256','STATUS.json','reporting.log') and '__pycache__' not in p.parts}
(out/'MANIFEST.json').write_text(json.dumps(files,indent=2)+'\n')
(out/'MANIFEST.sha256').write_text(sha(out/'MANIFEST.json')+'  MANIFEST.json\n')
for p,h in files.items():check(out/p,h)
