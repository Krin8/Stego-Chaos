from extension import *
import pandas as pd
gate('assemble sealed results')
ids=sorted(sel.DEV)
def table(name,rows):
 df=pd.DataFrame(rows);df.to_csv(out/(name+'.csv'),index=False)
 def fmt(x):return f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x)
 return '\n'.join(['| '+' | '.join(df.columns)+' |','|'+'---|'*len(df.columns),*['| '+' | '.join(map(fmt,row))+' |' for row in df.itertuples(index=False,name=None)]])
def verified(folder,file,manifest):
 d=root/'audit'/folder;p=d/manifest;check(p,p.with_suffix('.sha256').read_text().split()[0]);m=read(p);q=d/file
 hashes=m.get('files',m);check(q,hashes.get(file,hashes.get(str(q))));return q
r16=read(verified('round16/stageB_v2','RESULTS.json','STAGEB_RESULT_MANIFEST.json'))
l16=pd.DataFrame([dict(case=r['case_id'],**r['results']['selected']['liver']) for r in r16['patient_results']]).set_index('case').loc[ids]
l20=pd.read_csv(verified('round20','PER_CASE.csv','MANIFEST.json')).query("arm=='B1' and organ=='liver' and scope=='all-slice'").set_index('case').loc[ids]
p25=pd.read_csv(verified('round25_per_organ','PER_CASE.csv','MANIFEST.json'));l25=p25.query("organ=='liver'").set_index('case').loc[ids]
cases=[checked(out/'case_results'/f'{c}.json') for c in ids]
df=pd.DataFrame([dict(case=r['case'],fold=r['fold'],selected=e['K']==r['selected_K'],**e) for r in cases for e in r['metrics']]);table('PER_CASE',df)
summary=[]
groups=[(str(k),df[df.K==k]) for k in grid]+[('fold-selected',df[df.selected])]
for k,g in groups:
 for meth,v in g.groupby('method'):
  summary.append(dict(K=k,method=meth,cases=len(v),IoU=100*v.iou.mean(),IoU_SD=100*v.iou.std(),Dice=100*v.dice.mean(),Dice_SD=100*v.dice.std()))
s=table('K_RESULTS',summary)
choices=[checked(out/f'selected_{f}.json') for f in range(5)]
cg=table('CHOICES',[dict(fold=c['fold'],K=c['K'],threshold=c['choices'][str(c['K'])]['threshold_selected'],K_edge=c['K_edge'],threshold_edge=c['choices'][str(c['K'])]['threshold_selected'] in (.1,.5)) for c in choices])
v=df[(df.selected)&(df.method=='L3')].set_index('case').loc[ids]
ref=df[(df.K==48)&(df.method=='L3')].set_index('case').loc[ids]
assert np.allclose(ref.iou,p25.query("organ=='spleen'").set_index('case').loc[ids].iou,atol=1e-12,rtol=0)
livers={'Round 16 K-means':l16,'Round 25 whole-frame':l25,'Round 20 B1 hybrid':l20}
assembly=table('ASSEMBLY',[dict(liver_method=k,spleen_method='Round 25 ROI' if k=='Round 25 whole-frame' else 'Round 26 selected ROI',liver_IoU=100*w.iou.mean(),liver_Dice=100*w.dice.mean(),spleen_IoU=100*(ref if k=='Round 25 whole-frame' else v).iou.mean(),spleen_Dice=100*(ref if k=='Round 25 whole-frame' else v).dice.mean()) for k,w in livers.items()])
idx=np.random.default_rng(20261112).integers(0,128,(10000,128))
def paired(a,b,name):
 row=dict(contrast=name)
 for col in ['iou','dice']:
  diff=100*(a.loc[ids,col]-b.loc[ids,col]).to_numpy();lo,hi=np.quantile(diff[idx].mean(axis=1),[.005,.995]);row.update({col+'_delta':diff.mean(),col+'_low':lo,col+'_high':hi})
 return row
import itertools
ci=table('PAIRED',[paired(v,ref,'selected spleen minus K48')]+[paired(livers[a],livers[b],a+' minus '+b+' liver') for a,b in itertools.combinations(livers,2)])
w=table('WORST_FIVE',v.nsmallest(5,'iou').reset_index()[['case','fold','K','iou','dice']].assign(iou=lambda x:x.iou*100,dice=lambda x:x.dice*100))
below=v[v.iou<.40];table('BELOW_40',below.reset_index())
err=pd.DataFrame([dict(case=r['case'],fold=r['fold'],**{a+'_'+b:n for a in ['FN','FP'] for b,n in r['errors'][a].items()},roi_outside=r['errors']['roi_outside_voxels'],gt=r['errors']['gt_voxels']) for r in cases]);table('ERROR_BY_CASE',err)
et=table('ERROR_BANDS',[{'error':k,**{b:int(err[k+'_'+b].sum()) for b in ('0_to_3mm','over3_to_6mm','over6mm','total')}} for k in ('FN','FP')])
cover=err[err.case=='amos_0085'].iloc[0]
events=[json.loads(l) for l in (out/'MEMBER_OPENS.jsonl').read_text().splitlines()]
assert len([r for r in events if r['role']=='heldout_scoring'])==128 and all(r['case'] in sel.DEV and r['case'] not in sel.TEST for r in events)
save(out/'LABEL_USE_LEDGER.json',dict(DEV_member_opens=len(events),training=sum(r['role']=='outer_training' for r in events),heldout=128,TEST=0,MRI=0,actual_members=events))
report=f"""# Round 26 | AMOS CT development

128 development cases, five outer folds. All outcome tables use all native slices, pooling pixels within each case then weighting cases equally. The head was off. The image-only fit and cluster naming used only each fold's training images. L1 mapping, K selection and threshold calibration used training labels on every third slice.

## Spleen extension
{s}

All 640 K=48 maps and all five centre arrays matched the sealed reference bitwise. PARITY.json records timings and hashes. L1 uses a training-fitted multi-cluster subset. Hard N-dense chooses one cluster by mean patch prompt probability. L3 uses that cluster's soft membership, the sealed F1 chain and 3D largest component.

## Training-fold choices (every third slice)
{cg}

{'At least one fold chose a K-grid edge. Its optimum is not bracketed.' if any(c['K_edge'] for c in choices) else 'Every selected K is interior to the declared grid.'}

## Combined pipelines (all slices)
{assembly}

The unchanged Round 25 pair is reported as requested. Comparing all three liver candidates with the same selected spleen simply repeats the selected spleen score in each row. Organ masks remain separate.

| Liver setting | Round 16 | Round 25 |
|---|---|---|
| K | 8, 12, 16; joint liver/spleen development selection | 16, 32, 48; liver-only training L1 |
| Window | fixed −150 to 250 HU by amendment | same fixed window |
| Naming | N3 requires N1/N2 agreement | N-dense mean prompt evidence per cluster |
| Threshold | per-organ training-fold F1 threshold | per-organ training-fold F1 threshold |
| Scope | whole-frame, all-slice OOF | whole-frame, all-slice OOF, F1 plus 3D B1 |

The paired comparison measures the combined effect of these pipeline differences. Individual causal contributions are unverified.

## Paired differences (all slices, percentage points)
{ci}

99% paired patient bootstrap, 10,000 resamples, seed 20261112.

## Spleen errors (all slices)
{w}

{len(below)} cases below 40% IoU: {', '.join(below.index) or 'none'}. Selected spleen produced {int(v.empty_slice_fp.sum()):,} false-positive pixels across {int(v.empty_slices_with_fp.sum()):,} empty-reference slices. amos_0085 had {int(cover.roi_outside):,} of {int(cover.gt):,} reference spleen voxels outside the ROI ({100*cover.roi_outside/cover.gt:.3f}%).

{et}

Distance bands are disjoint distances to the GT voxel contour in mm. FN beyond 6 mm are interior; FP beyond 6 mm are exterior. ERROR_BY_CASE.csv contains the 128 case rows.

## Ledger and integrity
LABEL_USE_LEDGER.json lists actual archive label-member opens, with cases, folds and purposes. TEST and MRI opens were zero. The manifest digest is in MANIFEST.sha256.

## Unverified
External generalization and any optimum outside the declared grid. Development thresholds and cluster-subset diagnostics used labels from the other cases. No head training.
"""
(out/'REPORT.md').write_text(report)
files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ('MANIFEST.json','MANIFEST.sha256') and '__pycache__' not in p.parts}
(out/'MANIFEST.json').write_text(json.dumps(files,indent=2)+'\n')
(out/'MANIFEST.sha256').write_text(sha(out/'MANIFEST.json')+'  MANIFEST.json\n')
for p,h in files.items():check(out/p,h)
