from score import *
import platform
def report():
 gate('report');rs=list(csv.DictReader((out/'CASES.csv').open()));summ=[];ci=[];fail=[]
 idx=np.random.default_rng(20261112).integers(0,128,(10000,128))
 def get(a,u):return sorted([r for r in rs if r['selection']==a and r['render']==u],key=lambda r:r['case'])
 for label in (*arms,'finer','joint'):
  for u in ('U1','U2'):
   records=get(label,u);baseline=get('A0',u);assert [r['case'] for r in records]==cases==[r['case'] for r in baseline]
   for f in ('all',*map(str,range(5))):
    subset=[r for r in records if f=='all' or r['fold']==f]
    r=dict(selection=label,render=u,fold=f,n=len(subset),K=','.join(sorted({v['K'] for v in subset})))
    for metric in ('liver_iou','spleen_iou','liver_dice','spleen_dice','miou','liver_L1','spleen_L1','spleen_frag','liver_empty_fp_pixels','liver_empty_fp_slices','spleen_empty_fp_pixels','spleen_empty_fp_slices'):
     v=np.array([float(x[metric]) for x in subset]);r[metric]=int(v.sum()) if 'empty' in metric else (1 if metric=='spleen_frag' else 100)*v.mean()
    summ.append(r)
   dif=100*(np.array([[float(r[o+'_iou']) for o in ('liver','spleen')] for r in records])-np.array([[float(r[o+'_iou']) for o in ('liver','spleen')] for r in baseline]))
   for org,d in zip(('liver','spleen','mean'),[dif[:,0],dif[:,1],dif.mean(1)]):
    lo,hi=np.percentile(d[idx].mean(1),[.5,99.5]);ci.append(dict(selection=label,render=u,outcome=org,delta=d.mean(),lower=lo,upper=hi))
   for o in ('liver','spleen'):
    for i,r in enumerate(sorted(records,key=lambda v:float(v[o+'_iou']))):
     val=float(r[o+'_iou'])*100
     if i<5 or val<40:fail.append(dict(selection=label,render=u,organ=o,case=r['case'],rank=i+1,iou=val,worst5=i<5,below40=val<40))
 table('SUMMARY.csv',summ);table('PAIRED.csv',ci);table('FAILURES.csv',fail)
 sub=[r for r in ci if r['selection']=='finer' and r['render']=='U1'];m=sub[2];passes=m['delta']>=5 and m['lower']>0 and all(r['delta']>=0 for r in sub[:2])
 txt=f"""# Round 29 · Whole-frame resolution pilot
**{'ADVANCES' if passes else 'DOES NOT ADVANCE'}** under the predeclared resolution rule. On 128 AMOS development cases, every third slice (6,768 slices), the training-selected finer arm changed the mean of liver and spleen IoU by {m['delta']:+.3f} percentage points (paired 99% interval {m['lower']:+.3f} to {m['upper']:+.3f}). Liver changed by {sub[0]['delta']:+.3f} and spleen by {sub[1]['delta']:+.3f}. {'The finer procedure met all three criteria.' if passes else 'Finer whole-frame features did not meet the declared improvement criterion.'}

| Arm or training-selection procedure | Rendering | Liver IoU | Spleen IoU | Liver Dice | Spleen Dice | 16-class mIoU |
|---|---|---:|---:|---:|---:|---:|
"""
 for r in summ:
  if r['fold']=='all':txt+='| '+ ' | '.join([r['selection'],r['render']]+[f"{r[k]:.2f}" for k in ('liver_iou','spleen_iou','liver_dice','spleen_dice','miou')])+' |\n'
 txt+='\n## Each finer arm versus A0 on the same patients\n\n| Arm | Rendering | Liver delta [99% CI] | Spleen delta [99% CI] | Two-organ delta [99% CI] |\n|---|---|---:|---:|---:|\n'
 for a in (*arms[1:],'finer'):
  for u in ('U1','U2'):
   v=[r for r in ci if r['selection']==a and r['render']==u]
   txt+='| '+a+' | '+u+' | '+' | '.join(f"{r['delta']:+.2f} [{r['lower']:+.2f}, {r['upper']:+.2f}]" for r in v)+' |\n'
 txt+='\n## Held-out fold results and training-fitted diagnostics · U1\n\n| Arm | Fold | K | Liver IoU | Spleen IoU | Liver subset IoU | Spleen subset IoU | Spleen clusters >5%, mean |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
 for r in summ:
  if r['selection'] in arms and r['render']=='U1':
   txt+=f"| {r['selection']} | {r['fold']} | {r['K']} | {r['liver_iou']:.2f} | {r['spleen_iou']:.2f} | {r['liver_L1']:.2f} | {r['spleen_L1']:.2f} | {r['spleen_frag']:.2f} |\n"
 txt+='\n## Interpretation and methods\n\nA0 is the sealed 448 B12 control. A1 uses reflect padding of 8 on right and bottom; offsets (0,0), (0,8), (8,0), (8,8) populate [0::2,0::2], [0::2,1::2], [1::2,0::2], [1::2,1::2]. The imported Round 9 shifted function uses the 768 token channels in place of its 15 output channels and an identity output transform. No text embedding enters the pipeline. A2 resizes the body crop to 672 and uses the pretrained dynamic positional interpolation. A0 used its original CPU fp16 features; A1/A2 used MPS forwards and fp16 storage. Consequently the arm comparison also includes small possible backend numerical differences. All assignments use the imported deterministic CPU function. U2 uses the frozen guided filter on each cluster channel followed by argmax. Per-fold choices use only outer-training cases under U1; the same shared K applies to both organs. The finer procedure chooses between A1 and A2, and the joint procedure additionally allows A0. No held-out labels informed those choices.\n\n'
 txt+='Paired contrasts and 99% intervals: PAIRED.csv. Overall and per-fold results, L1 (independent best cluster subsets by organ, fitted on pooled training counts), mean number of clusters containing over 5% of spleen voxels, empty-slice FP pixels and counts: SUMMARY.csv. Worst five and every case below 40% IoU: FAILURES.csv. Per-case data and choices: CASES.csv and SELECTION_*.json. The mIoU averages present-class IoUs per patient.\n\n'
 actual=[json.loads(l) for l in (out/'MEMBER_OPENS.jsonl').read_text().splitlines()];assert len(actual)==640 and all(r['case'] in cases for r in actual)
 save('LEDGER.json',dict(DEV_label_opens=len(actual),heldout=sum(r['role']=='heldout_scoring' for r in actual),TEST=0,MRI=0,member_log='MEMBER_OPENS.jsonl',images='IMAGE_OPENS.jsonl',scope='only every-third slice used from decoded DEV label volumes'))
 provenance={}
 for a in arms:
  for f in range(5):
   for k in ks:
    src=(home/'round26/fits' if k==64 else maps.FIT_ROOT)/f'fold_{f}/W/batch0000'/f'K{k}_centers.npy' if a=='A0' else scratch/a/f'ctr{f}_{k}.npy'
    provenance[str(src)]=sha(src)
   if a!='A0':
    src=scratch/a/f'ids{f}.npy';provenance[str(src)]=sha(src)
 for src in [root/'audit/round9/v31.py',Path(maps.__file__),root/'audit/round26/PREDICTION_SEAL_W.json',cache/'ALL_DEV_CASES.json']:
  provenance[str(src)]=sha(src)
 save('FIT_PROVENANCE.json',dict(sha256=provenance,device='CPU float32 Lloyd and CPU assignment',feature_device='CPU A0 parity; Apple MPS finer features',torch=str(torch.__version__),numpy=np.__version__))
 txt+='## Resources and limitations\n\nInitial projection 7–11 hours under a 12-hour cap; full fp16 equivalent GiB A0 7.59 (reused), A1 30.36, A2 17.08, A3 30.36. A1 and A2 used case shards with feature hashes and deterministic replay. A3 omitted because its full cache exceeded available scratch above the 15-GiB reserve. No head training. A0 bitwise parity: 20 held-out triples passed (PARITY.json). TEST/MRI opens zero.\n\nUNVERIFIED: A3 accuracy, all-slice and locked-test generalization, and between-seed variability. MANIFEST.sha256 authenticates the final evidence manifest.\n'
 (out/'REPORT.md').write_text(txt)
 files={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.json','.jsonl','.md','.sha256','.py','.csv') and not p.name.startswith('MANIFEST')}
 save('MANIFEST.json',files);(out/'MANIFEST.sha256').write_text(sha(out/'MANIFEST.json')+'  MANIFEST.json\n');assert all(sha(out/p)==h for p,h in files.items())
if __name__=='__main__':report()
