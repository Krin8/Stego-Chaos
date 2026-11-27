"""Score globally sealed Round16 all-slice OOF outputs; DEVELOPMENT only."""
import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path('/Users/navneetbavineni/STEGO').resolve();AUD=ROOT/'audit/round16/stageB_v2';SCR=Path.home()/'stego_scratch/round16/stageB_v2';V=Path.home()/'stego_scratch/round16_v2';A=V/'stageA';CACHE=V/'features_third';ARCH=ROOT/'external_data/amos22/amos22.zip'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(SCR))
import json,hashlib,shutil,datetime,time,ast,zipfile,gzip
import numpy as np,torch,nibabel as nib
import torch.nn.functional as F
from scipy import ndimage as ndi
from nibabel.orientations import io_orientation,ornt_transform,apply_orientation
CANONICAL_ORIENTATION=np.array([[2,1],[1,-1],[0,-1]],dtype=float)
sys.path.insert(0,str(ROOT/'src'))
from chaos_preprocessing import normalize_pixels
torch.set_num_threads(2);torch.set_grad_enabled(False)
ORGS=('liver','spleen');IDS={'liver':6,'spleen':1};ARMS=('selected','baseline');ACTIVE_LABEL=None;ACTIVE_CONTEXT=None;SOURCES={}
DEV=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split());TEST=set((ROOT/'audit/round15/TEST.txt').read_text().split());assert len(DEV)==128 and len(TEST)==80 and not DEV&TEST
records={r['case_id']:r for r in json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in DEV};IMAGES={r['source_zip_member'] for r in records.values()};folds=json.loads((V/'fold_membership.json').read_text())['folds']
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30
 with (AUD/'FREE_SPACE_SCORING.jsonl').open('a') as f:f.write(json.dumps(dict(utc=utc(),unit=unit,free_GiB=free))+'\n')
 if free<15:raise RuntimeError('STOP below15GiB')
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,d):
 p=Path(p);gate('write '+str(p));p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.partial');q.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');os.replace(q,p)
def event(d):
 with (AUD/'LABEL_ACCESS_HELDOUT.jsonl').open('a') as f:f.write(json.dumps(dict(utc=utc(),**d))+'\n')
def guard(eventname,args):
 if eventname=='socket.connect':raise PermissionError('No network')
 if eventname=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];fl=args[2];wr=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(fl,int) and fl&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if wr:
   if not(p.is_relative_to(AUD) or p.is_relative_to(SCR) or str(p)=='/dev/null'):raise PermissionError('Prior write '+str(p))
  else:
   low=str(p).lower()
   if '/labelstr/' in low or '/labelsva/' in low or '/ground/' in low or 'scoring_masks' in low:raise PermissionError('Direct label path blocked')
   if p.exists() and p.stat().st_flags&0x40000000:raise PermissionError('Online-only '+str(p))
sys.addaudithook(guard)
_original_zip=zipfile.ZipFile.open
def zipopen(self,name,mode='r',*a,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name);p=Path(self.filename).resolve() if self.filename else None
 if p==ARCH:
  if mode!='r' or (member not in IMAGES and member!=ACTIVE_LABEL):raise PermissionError('External member blocked '+member)
  if member==ACTIVE_LABEL:event(dict(action='label_member_open',member=member,**ACTIVE_CONTEXT))
 elif p and (p.is_relative_to(SCR) or p.is_relative_to(A/'scores')):
  if mode!='r':raise PermissionError('Read only predictions')
 else:raise PermissionError('Unknown ZIP '+str(p))
 return _original_zip(self,name,mode,*a,**kw)
zipfile.ZipFile.open=zipopen

def reuse(path,names):
 text=path.read_text();SOURCES[str(path)]=sha_bytes(text.encode());tree=ast.parse(text)
 for name in names:
  n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),globals())
reuse(ROOT/'audit/round13/geometry.py',['to_canonical'])
reuse(ROOT/'audit/final_pipeline_n3/segment_ct.py',['inverse_grid','guided','largest'])
reuse(ROOT/'audit/round16/stageA_support/stageA_run.py',['load_archive_vol','render_f1'])
reuse(ROOT/'audit/round13/stage_b_ct/scorers.py',['counts_canonical','counts_native','metrics_a','metrics_b'])

def preflight():
 gate('scoring preflight');p=AUD/'ALLSLICE_GLOBAL_SEAL.json';h=sha_file(p);assert h==p.with_suffix('.sha256').read_text().strip();seal=json.loads(p.read_text());proof=json.loads((AUD/'ALLSLICE_SEAL_VERIFIED.json').read_text());assert proof['seal_sha256']==h
 assert seal['cases']==128 and seal['label_opens']==0 and not seal['partial_units_included']
 for p,hsh in seal['files'].items():gate('verify '+p);assert sha_file(p)==hsh,p
 assert sha_file(A/'stageA_manifest.json')==seal['stageA_v2_sha256']=='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69'
 m=json.loads((A/'stageA_manifest.json').read_text())
 for p,hsh in m['declaration_sha256'].items():assert sha_file(p)==hsh
 assert sha_file(ROOT/'audit/round16/DECLARED_ADDENDUM_5.md')=='7fc6e856514252de2c91032b0d2094d4ff942be74eac5e5ae8dac51677296a43'
 sels={}
 for fid in range(5):
  p=AUD/'selections'/f'fold_{fid}.json';assert sha_file(p)==seal['selection_sha256'][str(fid)];sels[fid]=json.loads(p.read_text());assert set(sels[fid]['heldout_cases'])==set(folds[str(fid)])
 atomic(AUD/'HELDOUT_SCORING_PRECHECK.json',dict(utc=utc(),seal_sha256=h,verified_files=len(seal['files']),selections=seal['selection_sha256'],producer_sha256=sha_file(__file__),source_sha256=SOURCES,labels_opened_before_precheck=0))
 return seal,m,sels

def score_case(case,fid,selection,seal,m,z):
 global ACTIVE_LABEL,ACTIVE_CONTEXT
 out=AUD/'heldout_counts'/(case+'.json');side=out.with_suffix('.sha256')
 if out.exists() and side.exists():assert sha_file(out)==side.read_text().strip();return json.loads(out.read_text())
 # Never silently reopen after an interrupted heldout decode.
 lp=AUD/'LABEL_ACCESS_HELDOUT.jsonl'
 if lp.exists():
  old=[json.loads(l) for l in lp.read_text().splitlines() if l]
  if any(e.get('case_id')==case and e.get('action')=='label_member_open' for e in old):raise RuntimeError('STOP incomplete heldout scoring unit already opened label: '+case)
 assert case in DEV and case not in TEST and case in selection['heldout_cases'] and case not in selection['training_cases']
 gate('heldout case '+case);start=time.monotonic();cp=SCR/'all_slices'/case;unit=json.loads((cp/'UNIT_SEAL.json').read_text());assert unit['selection_sha256']==seal['selection_sha256'][str(fid)]
 with np.load(cp/'masks.npz') as ar:
  shape=ar['shape'];bits=ar['bits'];assert tuple(shape)==(2,2,records[case]['canonical_shape'][0],512,512);preds=np.unpackbits(bits,axis=-1,count=512).astype(bool)
 cfg=selection['liver_only_sensitivity_selected'];k=int(cfg['K']);sp=A/'scores'/f'fold_{fid}'/f'K{k}'/(case+'.npz');assert sha_file(sp)==m['outputs_sha256'][str(sp.relative_to(A))]
 with np.load(sp) as ar:sensitivity_soft=ar['liver_soft']
 ACTIVE_LABEL=records[case]['source_zip_member'].replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/');ACTIVE_CONTEXT=dict(case_id=case,outer_fold=fid,role='own_fold_heldout',purpose='sealed all-slice OOF scoring and report-only sampled liver sensitivity',selection_sha256=seal['selection_sha256'][str(fid)],global_prediction_seal_sha256=sha_file(AUD/'ALLSLICE_GLOBAL_SEAL.json'),TEST=False,MRI=False)
 try:blob=z.read(ACTIVE_LABEL)
 finally:ACTIVE_LABEL=None
 nii=nib.Nifti1Image.from_bytes(gzip.decompress(blob));native=np.asarray(nii.dataobj);assert native.shape==tuple(records[case]['rule']['shape']) and np.allclose(nii.affine,np.asarray(records[case]['rule']['affine_ras']),rtol=0,atol=1e-4)
 labels=to_canonical(native,records[case]['rule']);assert labels.shape==tuple(records[case]['canonical_shape']);assert np.all(np.isin(np.unique(labels),np.arange(16)))
 event(dict(action='label_decoded',sha256=sha_bytes(blob),shape=list(labels.shape),**ACTIVE_CONTEXT))
 # Verify unchanged bytes against training-role decodes of this case, already documented.
 seen=[json.loads(l) for l in (AUD/'LABEL_ACCESS_STAGEB.jsonl').read_text().splitlines() if l];prev={e['sha256'] for e in seen if e.get('case_id')==case and e.get('action')=='label_decoded'};assert prev=={sha_bytes(blob)}
 results={}
 for ai,arm in enumerate(ARMS):
  results[arm]={}
  for oi,org in enumerate(ORGS):
   truth=labels==IDS[org];ca=counts_canonical(preds[ai,oi],truth);cb=counts_native(preds[ai,oi],native,nii.affine,IDS[org]);assert np.array_equal(ca,cb),(case,org,arm);ma=metrics_a(ca);mb=metrics_b(cb);assert ma==mb
   empty=(ca[:,0]+ca[:,2])==0;named=unit['naming'][str(unit['configuration']['K'] if arm=='selected' else 8)]['N3'][org]
   results[arm][org]=dict(**ma,counts=ca.tolist(),slice_count=len(ca),empty_gt_slices=int(empty.sum()),false_positive_pixels_on_empty_slices=int(ca[empty,1].sum()),empty_slices_with_any_fp=int((ca[empty,1]>0).sum()),abstained=named is None,named_cluster=named,independent_scorers_exact=True)
 meta=json.loads((CACHE/(case+'.json')).read_text());zs=meta['z_indices'];vol,ih=load_archive_vol(z,records[case]);assert ih==meta['image_member_sha256'];sc=[]
 for si,zi in enumerate(zs):
  gate('sampled sensitivity '+case+' '+str(zi));im=np.rint(normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.;mask=render_f1(sensitivity_soft[si],im,meta['boxes'][si],cfg['liver_threshold']);sc.append(counts_canonical(mask[None].astype(bool),(labels[zi]==6)[None])[0].tolist())
 sampled={arm:{org:metrics_a(np.asarray(results[arm][org]['counts'])[zs]) for org in ORGS} for arm in ARMS}
 d=dict(utc=utc(),case_id=case,fold=fid,results=results,selection_scope_sampled=sampled,liver_only_sensitivity=dict(configuration=cfg,counts=sc,**metrics_a(sc),scope='heldout every-third slices; report only; no teachers'),label_sha256=sha_bytes(blob),selection_sha256=seal['selection_sha256'][str(fid)],prediction_unit_sha256=sha_file(cp/'UNIT_SEAL.json'),seconds=time.monotonic()-start,producer_sha256=sha_file(__file__))
 atomic(out,d);side.write_text(sha_file(out)+'\n');print('HELDOUT_SCORED',case,flush=True);return d

def stats(values):
 x=np.asarray(values,float);return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else None,min=float(x.min()),max=float(x.max())) if len(x) else dict(n=0)
def summarize(rows,sels,seal):
 rows=sorted(rows,key=lambda d:d['case_id']);rng=np.random.RandomState(20261111);resamples=rng.randint(0,len(rows),(10000,len(rows)));summary={};deltas={}
 for arm in ARMS:
  summary[arm]={}
  for org in ORGS:
   chosen=[r for r in rows if not r['results'][arm][org]['abstained']]
   summary[arm][org]=dict(iou=stats([r['results'][arm][org]['iou']*100 for r in rows]),dice=stats([r['results'][arm][org]['dice']*100 for r in rows]),abstention_cases=len(rows)-len(chosen),conditional_iou=stats([r['results'][arm][org]['iou']*100 for r in chosen]),conditional_dice=stats([r['results'][arm][org]['dice']*100 for r in chosen]),empty_gt_slices=sum(r['results'][arm][org]['empty_gt_slices'] for r in rows),empty_gt_slices_with_fp=sum(r['results'][arm][org]['empty_slices_with_any_fp'] for r in rows),fp_pixels_empty_gt_slices=sum(r['results'][arm][org]['false_positive_pixels_on_empty_slices'] for r in rows))
 for org in ORGS:
  d=np.array([(r['results']['selected'][org]['iou']-r['results']['baseline'][org]['iou'])*100 for r in rows]);deltas[org]=dict(mean=float(d.mean()),ci99=np.quantile(d[resamples].mean(1),[.005,.995]).tolist(),patients_improved=int((d>0).sum()),per_case={r['case_id']:float(v) for r,v in zip(rows,d)})
 sampled={arm:{org:{metric:stats([r['selection_scope_sampled'][arm][org][metric]*100 for r in rows]) for metric in ['iou','dice']} for org in ORGS} for arm in ARMS};sensitivity={metric:stats([r['liver_only_sensitivity'][metric]*100 for r in rows]) for metric in ['iou','dice']}
 result=dict(utc=utc(),status='EXPLORATORY development evaluation',primary_scope='all slices, native canonical frame; pooled pixels per patient then mean/sample SD',summary=summary,paired_selected_minus_baseline_iou_points=deltas,bootstrap=dict(seed=20261111,resamples=10000,level=.99,unit='patient'),selection_scope_every_third=sampled,liver_only_sensitivity_heldout_every_third=sensitivity,selected_by_fold={str(f):s['selected'] for f,s in sels.items()},sensitivity_by_fold={str(f):s['liver_only_sensitivity_selected'] for f,s in sels.items()},edge_flags={str(f):s['edge_flags'] for f,s in sels.items()},patient_results=rows,TEST_label_opens=0,MRI_label_opens=0,all_slice_seal_sha256=sha_file(AUD/'ALLSLICE_GLOBAL_SEAL.json'))
 atomic(AUD/'RESULTS.json',result)
 lines=['# Round16 Stage B v2 report','', 'Exploratory AMOS DEVELOPMENT evaluation; liver primary, spleen separate. No locked TEST or MRI labels were opened. Teachers are label-assisted through K and organ thresholds chosen using other development cases. No model was trained.','', 'Primary: all-slice native-frame patient-pooled IoU/Dice, followed by patient mean and sample SD (ddof=1). Empty/empty metrics follow unchanged Round13 scorer (=1).','', '| Arm | Organ | IoU mean ± SD [min,max] | Dice mean ± SD [min,max] | N3 abstention cases |','|---|---|---|---|---|']
 def fmt(s):return f"{s['mean']:.2f} ± {s['sd']:.2f} [{s['min']:.2f},{s['max']:.2f}]" if s['n']>1 else ('UNAVAILABLE' if not s['n'] else f"{s['mean']:.2f}")
 for arm in ARMS:
  for org in ORGS:
   q=summary[arm][org];lines.append(f"| {arm} | {org} | {fmt(q['iou'])} | {fmt(q['dice'])} | {q['abstention_cases']}/128 |")
 lines+=['','## Fold selections','', '| Fold | K | Liver threshold | Spleen threshold | Edge flags |','|---|---|---|---|---|']
 for f,s in sels.items():q=s['selected'];lines.append(f"| {f} | {q['K']} | {q['liver_threshold']} | {q['spleen_threshold']} | {json.dumps(s['edge_flags'])} |")
 lines+=['','## Paired comparison against the frozen K8 / 0.30 baseline','']
 for org,d in deltas.items():lines.append(f"- {org}: {d['mean']:+.2f} IoU points; paired patient bootstrap 99% CI [{d['ci99'][0]:+.2f}, {d['ci99'][1]:+.2f}], {d['patients_improved']}/128 improved. 10,000 resamples, seed20261111.")
 lines+=['','## Spleen failure and conditional reporting','', 'The K-means spleen arm met the declared failure rule before scoring: N3 abstained in 13/15 Stage A v2 fits. Abstentions are empty masks in unconditional scores. No naming or configuration was changed in response. Recommend a separately declared dense-text-map spleen arm; it was not run.','']
 for arm in ARMS:
  for org in ORGS:
   q=summary[arm][org]
   if q['conditional_iou']['n']:lines.append(f"- {arm} {org}, conditional on N3 acceptance: n={q['conditional_iou']['n']}, IoU {fmt(q['conditional_iou'])}, Dice {fmt(q['conditional_dice'])}.")
 lines+=['','## Empty-label slices','']
 for arm in ARMS:
  for org in ORGS:
   q=summary[arm][org];lines.append(f"- {arm} {org}: {q['empty_gt_slices']} empty-label slices; {q['empty_gt_slices_with_fp']} have false positives; {q['fp_pixels_empty_gt_slices']} FP pixels.")
 lines+=['','## Selection-scope and liver-only sensitivity','', 'Selection scope was every third whole-volume slice. Inner CV was dropped by user amendment; selection used outer-training in-sample patient scores. Held-out OOF assessment uses the chosen procedure without accessing each case’s label for its own configuration. No grid was extended.','', '| Arm | Organ | Every-third OOF IoU | Every-third OOF Dice |','|---|---|---|---|']
 for arm in ARMS:
  for org in ORGS:lines.append(f"| {arm} | {org} | {fmt(sampled[arm][org]['iou'])} | {fmt(sampled[arm][org]['dice'])} |")
 lines += [f"| Liver-only selection sensitivity | liver | {fmt(sensitivity['iou'])} | {fmt(sensitivity['dice'])} |",'', 'The liver-only sensitivity changes no teacher or downstream setting. Its per-fold choices, all primary grid scores, and training-only spleen single/subset ceilings are in selections/fold_*.json.','', '## Per-case primary results','', '| Case | Fold | Selected liver IoU/Dice | Baseline liver IoU/Dice | Selected spleen IoU/Dice | Baseline spleen IoU/Dice |','|---|---|---|---|---|---|']
 for r in rows:
  vals=[f"{r['results'][arm][org]['iou']*100:.2f}/{r['results'][arm][org]['dice']*100:.2f}" for org in ORGS for arm in ARMS];lines.append(f"| {r['case_id']} | {r['fold']} | "+' | '.join(vals)+' |')
 lines+=['','## Evidence and limitations','', 'StageA v2 seal: '+seal['stageA_v2_sha256']+'. V1 remains superseded. Exact90-mask regression passed before labels. Selections were hashed before held-out scoring; all-slice outputs and teachers were sealed globally before held-out scoring. Independent canonical/native scorers agreed exactly.','', 'Teacher list: TEACHER_LIST.json; all-slice manifest: ALLSLICE_GLOBAL_SEAL.json; label accesses: LABEL_ACCESS_STAGEB.jsonl and LABEL_ACCESS_HELDOUT.jsonl. Source hashes are recorded in launch/precheck files.','', 'UNVERIFIED: true patient identity beyond metadata duplicate groups; unrecorded historical access; generalization to locked TEST or other cohorts; dense-text spleen alternative. No TEST inference, no training, no external downloads. All development patients informed this evaluation; these are not untouched test results.']
 (AUD/'REPORT.md').write_text('\n'.join(lines)+'\n')
 training=[json.loads(l) for l in (AUD/'LABEL_ACCESS_STAGEB.jsonl').read_text().splitlines() if l];held=[json.loads(l) for l in (AUD/'LABEL_ACCESS_HELDOUT.jsonl').read_text().splitlines() if l];topens=[e for e in training if e['action']=='label_member_open'];hopens=[e for e in held if e['action']=='label_member_open'];assert len(hopens)==128 and len({e['case_id'] for e in hopens})==128
 atomic(AUD/'LABEL_USE_LEDGER_FINAL.json',dict(utc=utc(),Stage_A_label_opens=0,StageB_training_member_opens=len(topens),StageB_heldout_member_opens=len(hopens),DEVELOPMENT_unique_cases=128,TEST_label_opens=0,MRI_label_opens=0,inference_label_opens=0,training_events_file='LABEL_ACCESS_STAGEB.jsonl',heldout_events_file='LABEL_ACCESS_HELDOUT.jsonl',note='Cases serve as training in four folds and heldout in their own fold; own-case labels never selected own configuration.'))
 files={str(p):sha_file(p) for p in [AUD/'RESULTS.json',AUD/'REPORT.md',AUD/'LABEL_USE_LEDGER_FINAL.json',AUD/'LABEL_ACCESS_STAGEB.jsonl',AUD/'LABEL_ACCESS_HELDOUT.jsonl',AUD/'TEACHER_LIST.json',AUD/'ALLSLICE_GLOBAL_SEAL.json']}
 for p in (AUD/'heldout_counts').glob('*.json'):files[str(p)]=sha_file(p)
 for p in (AUD/'selections').glob('*.json'):files[str(p)]=sha_file(p)
 atomic(AUD/'STAGEB_RESULT_MANIFEST.json',dict(utc=utc(),files=files,all_slice_seal_sha256=sha_file(AUD/'ALLSLICE_GLOBAL_SEAL.json'),source_sha256=SOURCES,producer_sha256=sha_file(__file__),TEST_label_opens=0,MRI_label_opens=0));(AUD/'STAGEB_RESULT_MANIFEST.sha256').write_text(sha_file(AUD/'STAGEB_RESULT_MANIFEST.json')+'\n');print('SCORING_REPORT_COMPLETE',flush=True)

def main():
 seal,m,sels=preflight();rows=[]
 with zipfile.ZipFile(ARCH) as z:
  for fid in range(5):
   for case in sorted(folds[str(fid)]):rows.append(score_case(case,fid,sels[fid],seal,m,z))
 summarize(rows,sels,seal)
if __name__=='__main__':main()
