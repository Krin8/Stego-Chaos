from measure30 import *
from collections import Counter
def report():
 gate('report');s=read(out/'SPLIT.json');cal,ev=s['cal'],s['evaluation'];star=read(out/'K_STAR.json')['K'];rs=list(csv.DictReader((out/'CASES.csv').open()));assert set(x['case'] for x in rs)==set(ev) and len(rs)==len(ev)*32
 summary=[];fail=[];paired=[];order=sorted(ev);idx=np.random.default_rng(20261112).integers(0,len(ev),(10000,len(ev)))
 for k in ks:
  for u in ('U1','U2'):
   for rule in ('MA','MD'):
    rows={}
    for pipe in ('A0','combined'):
     sub=sorted([r for r in rs if (r['K'],r['render'],r['mapping'],r['pipeline'])==(str(k),u,rule,pipe)],key=lambda r:r['case']);assert [r['case'] for r in sub]==order;rows[pipe]=sub
     for f in ('all','0','1','2','3','4'):
      rr=[r for r in sub if f=='all' or r['fold']==f];d=dict(K=k,selected=k==star,fold=f,n=len(rr),render=u,mapping=rule,pipeline=pipe)
      for key in ('liver_iou','liver_dice','spleen_iou','spleen_dice','overlap','spleen_fragmentation','liver_empty_fp_pixels','spleen_empty_fp_pixels','liver_empty_fp_slices','spleen_empty_fp_slices','liver_empty_slices','spleen_empty_slices'):
       vals=np.array([float(r[key]) for r in rr]);d[key]=(100*vals.mean() if key.endswith(('iou','dice')) else (vals.mean() if key=='spleen_fragmentation' else int(vals.sum())))
      summary.append(d)
     for org in ('liver','spleen'):
      for i,r in enumerate(sorted(sub,key=lambda r:float(r[org+'_iou']))):
       io=100*float(r[org+'_iou'])
       if i<5 or io<40:fail.append(dict(K=k,render=u,mapping=rule,pipeline=pipe,organ=org,case=r['case'],iou=io,rank=i+1,worst5=i<5,below40=io<40))
    for org in ('liver','spleen'):
     diff=100*np.array([float(y[org+'_iou'])-float(x[org+'_iou']) for x,y in zip(rows['A0'],rows['combined'])]);lo,hi=np.quantile(diff[idx].mean(1),[.005,.995])
     paired.append(dict(K=k,render=u,mapping=rule,organ=org,delta=diff.mean(),lower99=lo,upper99=hi))
 table('SUMMARY.csv',summary);table('PAIRED.csv',paired);table('FAILURES.csv',fail)
 def row(k,u,rule,pipe,f='all'):return next(r for r in summary if (r['K'],r['render'],r['mapping'],r['pipeline'],r['fold'])==(k,u,rule,pipe,f))
 l,sp=[next(r for r in paired if (r['K'],r['render'],r['mapping'],r['organ'])==(star,'U1','MA',o)) for o in ('liver','spleen')]
 passed=sp['delta']>=15 and sp['lower99']>0 and l['delta']>=-1
 text=f"""# Round 30 · Strict spleen-region clustering

**{'ADVANCES' if passed else 'DOES NOT ADVANCE'}.** Calibration selected one shared K={star} for all folds and both fits (grid edge: {star in (32,96)}). On {len(ev)} evaluation cases the combined map changed spleen IoU by {sp['delta']:+.3f} points (paired 99% CI {sp['lower99']:+.3f} to {sp['upper99']:+.3f}) and liver IoU by {l['delta']:+.3f} points versus whole-frame A0 at the same K. The required spleen gain is 15 points with positive lower bound; allowable liver loss is one point. Primary U1, outer-training M-A. Patient-mean IoU/Dice, native 512×512 resolution, every third canonical DEV slice throughout.

## Shared-K comparison · sampled slices
| K | Render | Mapping | Map | Liver IoU | Liver Dice | Spleen IoU | Spleen Dice | Overlap voxels |
|---:|---|---|---|---:|---:|---:|---:|---:|
"""
 for k in ks:
  for u in ('U1','U2'):
   for rule in ('MA','MD'):
    for pipe in ('A0','combined'):
     r=row(k,u,rule,pipe);text+=f"| {k} | {u} | {rule} | {pipe} | {r['liver_iou']:.2f} | {r['liver_dice']:.2f} | {r['spleen_iou']:.2f} | {r['spleen_dice']:.2f} | {r['overlap']} |\n"
 text+='\n## Evaluation by fold · sampled slices, selected global K, primary U1/M-A\n\n| Fold | Cases | A0 liver | Combined liver | A0 spleen | Combined spleen | Overlap voxels |\n|---:|---:|---:|---:|---:|---:|---:|\n'
 for f in map(str,range(5)):
  a=row(star,'U1','MA','A0',f);b=row(star,'U1','MA','combined',f);text+=f"| {f} | {a['n']} | {a['liver_iou']:.2f} | {b['liver_iou']:.2f} | {a['spleen_iou']:.2f} | {b['spleen_iou']:.2f} | {b['overlap']} |\n"
 rr=row(48,'U1','MA','combined');text+=f"\n## Calibration and interpretation\n\nOf 128 DEV cases, {len(cal)} were reserved before label access for independent K calibration and excluded from evaluation; {len(ev)} contributed to reported estimates. Each calibration case was scored using provisional mappings fitted on calibration cases outside its fold only. K_STAR.sha256 was written before evaluation labels opened. Evaluation mappings used original outer-training cases only. Paired intervals resample the {len(ev)} evaluation patients 10,000 times, seed 20261112. Fold-specific training winners in OUTER_TRAIN_DIAGNOSTIC files are descriptive. Class eligibility for the ROI is listed per fold/K/render in EVAL_MAPS files and ROI_CLASSES.csv. ROI bracket: body bounds computed from HU>-500 with disk opening and largest component, lower x boundary at 45% and lower y at 30%, stopping at the body right/bottom extent (patient-left/posterior under sealed orientation). Empty body fallback uses whole slice. No text prompt, threshold, head or morphology enters the decision. U2 filters the one-hot cluster channels then takes argmax.\n\nRound 26 reported 72.205% refined prompt-named ROI spleen IoU and 52.010% hard label-assisted spleen IoU at K48. The current fixed K48 hard result is {rr['spleen_iou']:.3f}% ({rr['spleen_iou']-72.205:+.3f} and {rr['spleen_iou']-52.010:+.3f} points respectively). These are contextual gaps. Evaluation cohort, slice scope and refinement differ; this design does not isolate a causal cost for removing prompts.\n"
 text+='\n## Artifacts and limitations\n\nCASES.csv contains per-case results. SUMMARY.csv includes every fold/K/render/mapping, spleen fragmentation (clusters each carrying >5% of total GT spleen voxels), empty-label FP pixels and slice counts. FAILURES.csv lists worst five and every case below 40 by organ and configuration. Single selected-K native maps for evaluation cases are in ~/stego_scratch/round30/combined_maps, stored in case/slice order with four 2-bit pixels per byte along x (least-significant first; 0 background, 1 spleen, 2 liver). The spleen receives every contested voxel. Direct pixel counts were verified against paired-cluster sufficient statistics. REPORT manifest in MANIFEST.sha256.\n\nUNVERIFIED: locked-test and all-slice generalization, between-seed variability, and a matched prompt-only ablation. True patient identity remains unverified beyond the duplicate-safe metadata grouping. No head training.\n'
 rc=[]
 for f in range(5):
  cfg=read(out/f'EVAL_MAPS_{f}.json');rc.extend(dict(fold=f,config=k,ROI_classes=' '.join(map(str,x['R']['classes']))) for k,x in cfg.items())
 table('ROI_CLASSES.csv',rc)
 inputs={}
 for c in ev:
  p=scratch/'combined_maps'/(c+'.npz');h=p.with_suffix('.sha256').read_text();check(p,h);inputs[str(p)]=h
 for f in range(5):
  for k in ks:
   for a in ('W','R'):
    d=(scratch/'fits' if (a=='W' and k>=64) or (a=='R' and k==48) else (home/'round26/fits' if k>=64 else maps.FIT_ROOT))/f'fold_{f}'/a/'batch0000';p=d/f'K{k}_centers.npy';inputs[str(p)]=sha(p)
 save('OUTPUT_AND_CENTRE_HASHES.json',inputs)
 logs=[json.loads(v) for v in (out/'MEMBER_OPENS.jsonl').read_text().splitlines()];phases=[json.loads(v) for v in (out/'PHASE_OPENS.jsonl').read_text().splitlines()]
 assert len(logs)==len(phases)==640 and all(a['member']==b['member'] and a['case'] in cases for a,b in zip(logs,phases))
 save('LABEL_USE_LEDGER.json',dict(member_opens='MEMBER_OPENS.jsonl',purpose='PHASE_OPENS.jsonl',DEV=640,TEST=0,MRI=0,by_phase=dict(Counter(x['phase'] for x in phases)),calibration_cases=cal,evaluation_cases=ev))
 primary=row(star,'U1','MA','combined')
 text+='\n## Hard-map diagnostics · every third slice, primary U1/M-A\n\n| Organ | Worst five cases (IoU %) | Cases below 40% | FP pixels on empty slices | Empty slices with FP / total |\n|---|---|---:|---:|---:|\n'
 for organ in ('liver','spleen'):
  failures=[r for r in fail if (r['K'],r['render'],r['mapping'],r['pipeline'],r['organ'])==(star,'U1','MA','combined',organ)]
  worst=', '.join(f"{r['case']} ({r['iou']:.2f})" for r in failures if r['worst5'])
  text+=f"| {organ.title()} | {worst} | {sum(r['below40'] for r in failures)} | {primary[organ+'_empty_fp_pixels']:,} | {primary[organ+'_empty_fp_slices']:,} / {primary[organ+'_empty_slices']:,} |\n"
 a=row(star,'U1','MA','A0');text+=f"\nMean clusters carrying more than 5% of each case's spleen were {a['spleen_fragmentation']:.2f} whole-frame and {primary['spleen_fragmentation']:.2f} inside the ROI. The overlap rule assigned {primary['overlap']:,} contested voxels to spleen.\n"
 w=read(out/'W_PARITY.json');r=read(out/'R_PARITY.json');spaces=[json.loads(v) for v in (out/'SPACE.jsonl').read_text().splitlines()]
 text+=f"\n## Run verification and label access\n\nWhole-frame replay matched all {sum(x['patches'] for x in w):,} assignments across {len(w)} held-out combinations. The K48 ROI replay matched {sum(x['words'] for x in r):,} float32 centre coefficients across {len(r)} folds. Runtime projection was 4–7 h under a 12 h cap. Elapsed time through reporting was {(time.time()-(out/'DECLARED.md').stat().st_mtime)/3600:.2f} h. Minimum logged scratch capacity was {min(x[1] for x in spaces):.2f} GiB. The member ledger records {len(logs)} DEV volume opens. TEST and MRI opens were zero.\n"
 (out/'REPORT.md').write_text(text);files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.md','.sha256','.json','.csv','.jsonl','.py') and not p.name.startswith('MANIFEST')};save('MANIFEST.json',files);(out/'MANIFEST.sha256').write_text(sha(out/'MANIFEST.json')+'  MANIFEST.json\n');assert all(sha(out/n)==h for n,h in files.items())
if __name__=='__main__':report()
