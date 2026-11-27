"""Read-only scientific verification; writes only Round7 verification/final manifest."""
import hashlib, json, math, statistics
from pathlib import Path
from datetime import datetime, timezone
P=Path(__file__).resolve().parent
ROOT=P.parents[1]
def read(p): return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def near(a,b): assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9),(a,b)
def stats(v,s):
 for k,x in dict(mean=statistics.mean(v),sd=statistics.stdev(v),min=min(v),max=max(v)).items():near(x,s[k])
checks={}
seal=read(P/'STAGE_A_SEAL.json')
for n,h in seal['files'].items():assert sha(P/n)==h,n
checks['stageA_files_verified']=len(seal['files'])
assert sha(P/'DECLARED.md')==seal['declaration_sha256']
for n in ['MRI_INPUT_HASHES.json','TIMING.json','stageA_ledger.json']:
 d=read(P/n);d=d if n=='MRI_INPUT_HASHES.json' else d['verified']
 for name,h in d.items():assert sha(name)==h,name
 checks[n+'_verified']=len(d)
r6dir=ROOT/'audit/round6_mri'
assert sha(r6dir/'FINAL_MANIFEST.json')=='be5f106ceb285d48cec06f7596fd1a2c734c4fe7037923e9edf4f87fa37b6753'
r6seal=read(r6dir/'FINAL_MANIFEST.json')
for n,h in r6seal['files'].items():assert sha(r6dir/n)==h,n
checks['unchanged_round6_files']=len(r6seal['files'])
b=read(P/'stageB_ledger.json');assert b['started']>seal['timestamp'];assert b['seal_sha256']==sha(P/'STAGE_A_SEAL.json')
for n in ['benchmark_ledger.json','stageA_ledger.json']:
 d=read(P/n);assert not any(x['label'] for x in d['reads'])
checks['stageA_label_events']=0
# Identify CT train mask filenames without opening those files.
recs=read(P/'records.json');train_stems={r['stem'] for r in recs if r['split']=='train'}
assert not any(Path(x['path']).stem in train_stems and any(t in x['path'] for t in ['/Ground/','/labels/','/masks/']) for x in b['reads'])
checks['CT_train_mask_reads']=0
ct=read(P/'CT_RESULTS.json');keys=['pooled_iou','pooled_dice','mean_slice_iou','mean_slice_dice']
for r in ct['rows']:
 tp,fp,fn=(r[k] for k in ['tp','fp','fn']);near(r['pooled_iou'],tp/(tp+fp+fn));near(r['pooled_dice'],2*tp/(2*tp+fp+fn))
 ss=[s for s in ct['slices'] if all(s[k]==r[k] for k in ['input','arm','kind','scoring','patient'])]
 assert len(ss)==r['slices'];near(r['mean_slice_iou'],statistics.mean(s['iou'] for s in ss));near(r['mean_slice_dice'],statistics.mean(s['dice'] for s in ss))
for r in ct['summary']:
 for k in keys:stats([100*x[k] for x in r['patients']],r[k])
 if r['arm'].endswith('seedmean'):
  for p in r['patients']:
   rr=[v for v in ct['rows'] if all(v[k]==r[k] for k in ['input','kind','scoring']) and v['patient']==p['patient'] and v['arm'].startswith('K8')]
   assert len(rr)==3
   for k in keys:near(p[k],statistics.mean(v[k] for v in rr))
checks['CT_patient_rows_verified']=len(ct['rows'])
for r in read(P/'MRI_CONFUSION.json'):
 cm=r['confusion'];pcs=r['patient_confusions'];assert len(pcs)==20
 for i in range(5):
  for j in range(5):
   assert cm[i][j]==sum(m[i][j] for m in pcs.values())
   near(r['row_percent'][i][j],100*cm[i][j]/sum(cm[i]))
 near(r['right_kidney_to_liver'],cm[1][0]/sum(cm[1]));near(r['direct_RK_liver_overlap'],r['RK_in_liver']/r['RK_truth'])
checks['MRI_confusion_matrices_verified']=4
rs=read(P/'ROUND6_STATS.json');assert len(rs)==256
for r in rs:
 assert len(r['patients'])==(20 if r['scope']=='all20' else 4)
 for k,v in r['metrics'].items():
  stats([100*x[k] for x in r['patients']],v['summary'])
  c=v['contrast']
  if r['role']=='invalid-baseline descriptive control':assert c is None
  if c:
   lo,hi=c['ci99'];assert c['status']==('not distinguishable' if lo<=0<=hi else 'distinguishable')
checks['Round6_rows_verified']=len(rs)
checks['timestamp']=datetime.now(timezone.utc).isoformat();checks['status']='PASS'
(P/'FINAL_VERIFICATION.json').write_text(json.dumps(checks,indent=2)+'\n')
files={}
for f in sorted(P.rglob('*')):
 if not f.is_file() or any(s in f.relative_to(P).parts for s in ['mpl','__pycache__','torchinductor_navneetbavineni']):continue
 if f.name in ['FINAL_MANIFEST.json','final_manifest.sha256']:continue
 files[str(f.relative_to(P))]=sha(f)
manifest={'timestamp':datetime.now(timezone.utc).isoformat(),'status':'complete; exploratory','declaration_sha256':sha(P/'DECLARED.md'),'stageA_seal_sha256':sha(P/'STAGE_A_SEAL.json'),'files':files}
(P/'FINAL_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
digest=sha(P/'FINAL_MANIFEST.json');(P/'final_manifest.sha256').write_text(digest+'  FINAL_MANIFEST.json\n')
print(json.dumps(checks,indent=2));print('FINAL_MANIFEST_SHA256',digest)
