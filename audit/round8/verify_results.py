"""Independent arithmetic, sealing and label-ledger checks. No labels reopened."""
from pathlib import Path
import hashlib,json,statistics,math,datetime
P=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def near(a,b):assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-8),(a,b)
seal=read(P/'STAGE_A_SEAL.json')
for n,h in seal['files'].items():assert sha(P/n)==h,n
for n,h in seal['reused'].items():assert sha(n)==h,n
res=read(P/'RESULTS.json');fields=['iou','dice','mean_slice_iou','mean_slice_dice']
for r in res['rows']:
 tp,fp,fn=(r[k] for k in ['tp','fp','fn']);near(r['iou'],tp/max(1,tp+fp+fn));near(r['dice'],2*tp/max(1,2*tp+fp+fn))
for r in res['summary']:
 rs=[v for v in res['rows'] if all(v[k]==r[k] for k in ['group','sequence','input','kind','scale','organ']) and v['patient'] in r['patient_ids']]
 if r['arm']=='K8-seedmean':
  data={f:[statistics.mean(next(v[f] for v in rs if v['patient']==p and v['arm']==f'K8-s{s}') for s in range(3)) for p in r['patient_ids']] for f in fields}
 else:data={f:[v[f] for v in rs if v['arm']==r['arm']] for f in fields}
 assert all(len(v)==len(r['patient_ids']) for v in data.values())
 for k,v in data.items():
  v=[x*100 for x in v];s=r['metrics'][k]
  for f,x in dict(mean=statistics.mean(v),sd=statistics.stdev(v),min=min(v),max=max(v)).items():near(s[f],x)
for r in res['contrasts']:
 for c in r['metrics'].values():
  lo,hi=c['ci99'];assert c['status']==('not distinguishable' if lo<=0<=hi else 'distinguishable')
ledgers=read(P/'LABEL_LEDGER_SUMMARY.json')
for r in ledgers:
 if r['file']!='stageB_ledger.json':assert r['raw_mask_opens']==0 and r['flagged']==0
b=read(P/'stageB_ledger.json');assert b['started']>seal['timestamp'];assert b['stageA_seal_sha256']==sha(P/'STAGE_A_SEAL.json')
for n in ['T1DUAL','T2SPIR']:
 ck=read(P/n/'checks.json');params=read(P/'PARAMETERS.json');assert ck['prompts']==params['prompts'][n];assert len(ck['base_exact_match_indices'])==3
 index=read(P/n/'index_final.json');assert index['organ-only']['path'].endswith('/organ3.npy')
for reso in ['224','448']:assert read(P/'CT'/reso/'checks.json')['exact_prior_val_prediction_match']
d=read(P/'external_dry_run/DRY_RUN.json');assert d['label_files_opened']==[] and not d['external_data_run']
result=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),sealed_files_verified=len(seal['files']),reused_files_verified=len(seal['reused']),patient_rows_verified=len(res['rows']),summary_rows_verified=len(res['summary']),contrast_rows_verified=len(res['contrasts']),completed_logged_prediction_subprocess_label_reads=0,initial_CT224_read_history='UNVERIFIED: process failed before ledger flush; label guard was active',global_preseal_label_blind=False,protocol_deviation='one orchestrator read of label-derived metadata; explicitly documented',arithmetic_and_integrity='PASS',external_data_evaluated=False)
(P/'VERIFICATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
files={}
for p in sorted(P.rglob('*')):
 if not p.is_file() or any(s in ['mpl','.cache','__pycache__'] or s.startswith('torchinductor') or s.startswith('tmp') for s in p.relative_to(P).parts):continue
 if p.name in ['FINAL_MANIFEST.json','final_manifest.sha256']:continue
 files[str(p.relative_to(P))]=sha(p)
man=dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='complete exploratory; pre-seal label-derived metadata access disclosed',declaration_sha256=sha(P/'DECLARED.md'),frozen_v3_sha256=sha(P/'FROZEN_V3.md'),stageA_seal_sha256=sha(P/'STAGE_A_SEAL.json'),files=files)
(P/'FINAL_MANIFEST.json').write_text(json.dumps(man,indent=2)+'\n');(P/'final_manifest.sha256').write_text(sha(P/'FINAL_MANIFEST.json')+'  FINAL_MANIFEST.json\n');print('FINAL_MANIFEST',sha(P/'FINAL_MANIFEST.json'))
