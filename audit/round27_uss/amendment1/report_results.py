from common import *
import csv,itertools
from collections import Counter
import numpy as np
def table(name,rows):
 with (out/(name+'.csv')).open('w') as fp:
  w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=[];foldrows=[]; choices=[]; inventory={};orgs={'liver':6,'spleen':1}
for f in range(5):
 gate('report fold '+str(f))
 p=out/f'selection_{f}.json';check(p,p.with_suffix('.sha256').read_text());s=read(p);choices.append(s['choice'])
 sources={'training':s,'evaluated':read(out/f'transductive_{f}.json')}
 for c in folds[str(f)]:
  p=scratch/'confusion'/f'fold{f}'/(c+'.npz');rc=p.with_suffix('.json');check(p,read(rc)['sha']);inventory[str(rc)]=sha(rc)
  with np.load(p) as z:
   truth=z['truth']
   for v,k,u in itertools.product(features,ks,['U1','U2']):
    key=f'{v}_{k}_{u}';raw=z[key];counts=z[key+'_n']
    for scope,rule in itertools.product(sources,['M-A','M-B','M-C']):
     m=np.array(sources[scope]['mappings'][key+'_'+rule]);h=raw if rule!='M-B' else np.stack([raw.sum(axis=1)-raw[:,6]-raw[:,1],raw[:,6],raw[:,1]],axis=1)
     tp=np.array([h[m==i,i].sum() for i in range(h.shape[1])]);pred=np.array([h[m==i].sum() for i in range(h.shape[1])]);gt=h.sum(axis=0);union=gt+pred-tp
     r=dict(case=c,fold=f,feature=v,K=k,render=u,rule=rule,scope=scope,selected=f'{v}_{k}'==s['choice'],mean_present_class_iou=np.mean(tp[union>0]/union[union>0]))
     for name,i in orgs.items():
      j=(1 if name=='liver' else 2) if rule=='M-B' else i
      empty=truth[:,i]==0;ec=counts[empty][:,m==j].sum(axis=1)
      r.update({name+'_iou':tp[j]/union[j] if union[j] else 1.,name+'_dice':2*tp[j]/(pred[j]+gt[j]) if pred[j]+gt[j] else 1.,name+'_empty_fp_voxels':int(ec.sum()),name+'_empty_fp_slices':int((ec>0).sum()),name+'_clusters_over_5pct':int(np.sum(raw[:-1,i]>.05*raw[:,i].sum()))})
     rows.append(r)
table('PER_CASE_ALL',rows)
from collections import defaultdict
def grouped(keys):
 groups=defaultdict(list)
 for r in rows:groups[tuple(r[k] for k in keys)].append(r)
 return groups
for name,keys in [('FOLD',['fold','feature','K','render','rule','scope']),('SUMMARY',['feature','K','render','rule','scope'])]:
 summaries=[]
 for ix,rs in grouped(keys).items():
  d=dict(zip(keys,ix));d['cases']=len(rs)
  for key in ('liver_iou','spleen_iou','liver_dice','spleen_dice','mean_present_class_iou'):
   vals=[r[key] for r in rs];d[key]=np.mean(vals);d[key+'_sd']=np.std(vals,ddof=1)
  for organ in orgs:
   for suffix in ('empty_fp_voxels','empty_fp_slices'):d[organ+'_'+suffix]=sum(r[organ+'_'+suffix] for r in rs)
  summaries.append(d)
 table(name,summaries)
primary=sorted([r for r in rows if r['scope']=='training' and r['rule']=='M-A' and r['render']=='U1' and r['selected']],key=lambda r:r['case'])
assert [r['case'] for r in primary]==cases
table('PRIMARY',primary)
bad=[]
for org in orgs:
 ordered=sorted(primary,key=lambda r:r[org+'_iou'])
 for i,r in enumerate(ordered):
  if i<5 or r[org+'_iou']<.4:bad.append(dict(organ=org,case=r['case'],rank=i+1,iou=r[org+'_iou'],worst5=i<5,below40=r[org+'_iou']<.4))
table('FAILURES',bad)
idx=np.random.default_rng(20261112).integers(0,128,(10000,128));paired=[]
def contrast(a,b,x,y,org):
 d=100*(np.array(x)-np.array(y));lo,hi=np.quantile(d[idx].mean(axis=1),[.005,.995]);paired.append(dict(first=a,second=b,organ=org,mean_points=d.mean(),lower99=lo,upper99=hi))
grid={(v,k):sorted([r for r in rows if (r['feature'],r['K'],r['rule'],r['scope'],r['render'])==(v,k,'M-A','training','U1')],key=lambda r:r['case']) for v in features for k in ks}
for k in ks:
 for v,w in itertools.combinations(features,2):
  for org in orgs:contrast(f'{v}_{k}',f'{w}_{k}',[r[org+'_iou'] for r in grid[v,k]],[r[org+'_iou'] for r in grid[w,k]],org)
histfile=root/'audit/round24/stageb_v3/PER_CASE_ALL_SLICES.csv'
hist=list(csv.DictReader(histfile.open()))
for nm in ('W_K48','ROI_selected'):
 for org in orgs:
  rr={r['case']:float(r['iou']) for r in hist if r['organ']==org and r['method']=='L3' and ((nm=='W_K48' and (r['arm'],r['K'],r['batch'])==('W','48','0')) or (nm=='ROI_selected' and r['arm']=='R' and r['selected']=='True'))}
  assert set(rr)==set(cases)
  contrast('selected',nm,[r[org+'_iou'] for r in primary],[rr[c] for c in cases],org)
table('PAIRED_99CI',paired)
opens=[json.loads(l) for l in (out/'MEMBER_OPENS.jsonl').read_text().splitlines()];assert all(r['case'] in cases for r in opens)
save(out/'SCORING_LEDGER.json',dict(actual_member_log='MEMBER_OPENS.jsonl',scope='all native slices in each decoded volume for matching or scoring; historical helper metadata about sampled rows does not describe this evaluation',development_opens=len(opens),by_role=dict(Counter(r['role'] for r in opens)),test=0,mri=0,first_check_ledger='../LABEL_USE_LEDGER.json'))
save(out/'HELDOUT_RECEIPTS.json',inventory)
def pct(key):return f"{100*np.mean([r[key] for r in primary]):.4f}%"
txt=f"""# Round 27 AMOS CT development results

All five training folds selected P1 at K=32, inside the grid of 16, 32 and 48. Across 128 held-out development cases, liver IoU was {pct('liver_iou')} and spleen IoU was {pct('spleen_iou')}. Liver Dice was {pct('liver_dice')} and spleen Dice was {pct('spleen_dice')}. The primary readout used nearest-neighbour rendering of raw cluster IDs and a 16-class one-to-one Hungarian mapping fitted on each outer training set. Figures are patient means over all native slices. Labels informed evaluation mapping and configuration selection. The five P1 heads each completed 500 updates on outer-training images. B12 used the earlier fold-local trained heads. B11 and V12 used the same residual with different skip features.

The initial head-off control and the original parity stop remain in the parent report. The amended trained-centre check reproduced all five B12 K48 fits bitwise. ALL_IDS_SEAL.json records the prediction receipts for all 128 cases. The matched full tables cover both renderings and all three mappings. Rows marked evaluated use held-out labels to fit their own mapping and are optimistic. Mean present-class IoU is macro-averaged within each patient before averaging patients. Each organ has its own IoU and Dice.

| Feature at K32, primary protocol | Liver IoU | Spleen IoU |
|---|---:|---:|
"""
for v in features:
 rs=grid[v,32];txt+=f"| {v} | {100*np.mean([r['liver_iou'] for r in rs]):.2f}% | {100*np.mean([r['spleen_iou'] for r in rs]):.2f}% |\n"
txt+='\n## Historical comparisons\n\nDifferences below are selected Round 27 minus the historical pipeline, in percentage points. The whole-frame and ROI references used organ naming and refinement, with development-label calibration. The ROI pipeline also changes the field of view.\n\n| Reference | Organ | Difference | Paired 99% interval |\n|---|---|---:|---:|\n'
for r in paired[-4:]:txt+=f"| {r['second']} | {r['organ']} | {r['mean_points']:.2f} | [{r['lower99']:.2f}, {r['upper99']:.2f}] |\n"
txt+='\n## Result files\n\nSUMMARY.csv and FOLD.csv cover each configuration, mapping and render. PER_CASE_ALL.csv includes fragmentation and empty-slice false positives. FAILURES.csv lists the five lowest cases and every case below 40% for each organ. PAIRED_99CI.csv contains the matched feature and historical comparisons, using 10,000 patient resamples with seed 20261112. PRIMARY.csv lists all selected held-out predictions by case. SCORING_LEDGER.json summarizes the actual development member opens. TEST and MRI opens were zero. MANIFEST.sha256 authenticates MANIFEST.json.\n\n## UNVERIFIED\n\nLocked-test performance and variation across training seeds remain unmeasured. A future authorized final refit would fit the P1 head and K32 centres on all development images, lock the artifacts and development evaluation mapping, then generate test IDs before scoring. No all-development refit was performed.\n'
(out/'REPORT.md').write_text(txt)
files={str(p.name):sha(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.md','.json','.sha256','.csv','.py','.jsonl') and not p.name.startswith('MANIFEST')}
save(out/'MANIFEST.json',dict(files=files,historical_reference=sha(histfile)))
(out/'MANIFEST.sha256').write_text(sha(out/'MANIFEST.json')+'  MANIFEST.json\n')
for name,h in files.items():check(out/name,h)
print(txt[:390])
