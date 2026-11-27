"""Round16 v2 declared selection; only outer-training DEV labels are permitted."""
import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path('/Users/navneetbavineni/STEGO').resolve();AUD=ROOT/'audit/round16/stageB_v2';SCR=Path.home()/'stego_scratch/round16/stageB_v2';V=Path.home()/'stego_scratch/round16_v2';A=V/'stageA';CACHE=V/'features_third';ARCH=ROOT/'external_data/amos22/amos22.zip'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(SCR),MPLCONFIGDIR=str(SCR/'mpl'))
import json,hashlib,shutil,datetime,ast,time,zipfile,gzip,argparse
import numpy as np,torch,nibabel as nib
import torch.nn.functional as F
from scipy import ndimage as ndi
sys.path.insert(0,str(ROOT/'src'))
from chaos_preprocessing import normalize_pixels
from nibabel.orientations import io_orientation,ornt_transform,apply_orientation
CANONICAL_ORIENTATION=np.array([[2,1],[1,-1],[0,-1]],dtype=float)
torch.set_num_threads(2);torch.set_grad_enabled(False)
KS=(8,12,16);THRS=(.50,.40,.30,.25,.20,.15,.10);ORGS=('liver','spleen');IDS={'liver':6,'spleen':1};SOURCES={};ACTIVE_LABEL=None;ACTIVE_CONTEXT=None
DEV=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split());TEST=set((ROOT/'audit/round15/TEST.txt').read_text().split());assert len(DEV)==128 and len(TEST)==80 and not DEV&TEST
folds=json.loads((V/'fold_membership.json').read_text())['folds'];records={r['case_id']:r for r in json.loads((ROOT/'audit/round13/HEADER_CENSUS.json').read_text())['records'] if r['case_id'] in DEV}
assert len(records)==128
IMAGES={r['source_zip_member'] for r in records.values()}
LABELS={c:r['source_zip_member'].replace('/imagesTr/','/labelsTr/').replace('/imagesVa/','/labelsVa/') for c,r in records.items()}
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def gate(unit):
 free=shutil.disk_usage(SCR).free/2**30
 with (AUD/'FREE_SPACE_STAGEB.jsonl').open('a') as f:f.write(json.dumps(dict(utc=utc(),unit=unit,free_GiB=free))+'\n')
 if free<15:raise RuntimeError('STOP below15GiB '+str(free))
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic(p,d):
 p=Path(p);gate('write '+str(p));p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial');tmp.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');os.replace(tmp,p)
def event(d):
 with (AUD/'LABEL_ACCESS_STAGEB.jsonl').open('a') as f:f.write(json.dumps(dict(utc=utc(),**d))+'\n')
def guard(eventname,args):
 if eventname=='socket.connect':raise PermissionError('No network')
 if eventname=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];fl=args[2];wr=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(fl,int) and fl&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if wr:
   if not(p.is_relative_to(AUD) or p.is_relative_to(SCR) or str(p)=='/dev/null'):raise PermissionError('Write outside new outputs '+str(p))
  else:
   low=str(p).lower()
   if '/labelstr/' in low or '/labelsva/' in low or '/ground/' in low or 'scoring_masks' in low:raise PermissionError('Direct label path forbidden '+str(p))
   if p.exists() and p.stat().st_flags&0x40000000:raise PermissionError('Online-only '+str(p))
sys.addaudithook(guard)
_original_zipopen=zipfile.ZipFile.open
def zipopen(self,name,mode='r',*a,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name);p=Path(self.filename).resolve() if self.filename else None
 if p==ARCH:
  if mode!='r':raise PermissionError('Archive readonly')
  if member not in IMAGES and member!=ACTIVE_LABEL:raise PermissionError('External member forbidden '+member)
  if member==ACTIVE_LABEL:event(dict(action='label_member_open',member=member,**ACTIVE_CONTEXT))
 elif p is not None and p.is_relative_to(A/'scores'):
  if mode!='r' or member not in ('cluster_ids.npy','liver_soft.npy','spleen_soft.npy'):raise PermissionError(member)
 elif p is not None and p.is_relative_to(SCR):pass
 else:raise PermissionError('Unknown ZIP '+str(p))
 return _original_zipopen(self,name,mode,*a,**kw)
zipfile.ZipFile.open=zipopen

def reuse(path,names):
 text=path.read_text();SOURCES[str(path)]=sha_bytes(text.encode());tree=ast.parse(text)
 for name in names:
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
  exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),globals())
reuse(ROOT/'audit/round13/geometry.py',['to_canonical'])
reuse(ROOT/'audit/final_pipeline_n3/segment_ct.py',['inverse_grid','guided','largest'])
reuse(ROOT/'audit/round16/stageA_support/stageA_run.py',['load_archive_vol','render_f1'])
reuse(ROOT/'audit/round13/stage_b_ct/scorers.py',['counts_canonical','counts_native','metrics_a','metrics_b'])
# Exact frozen morphology statements after the guided-field computation. Cache the identical field across thresholds.
source=ROOT/'audit/round16/stageA_support/stageA_run.py';tree=ast.parse(source.read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='render_f1')
post=ast.FunctionDef(name='post_guided',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg='field'),ast.arg(arg='thr')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=node.body[2:],decorator_list=[])
# The first statement on source line314 contains pred=largest(guided(...)); replace only that call with the precomputed identical field.
class FieldReuse(ast.NodeTransformer):
 def visit_Call(self,n):
  if isinstance(n.func,ast.Name) and n.func.id=='guided':return ast.copy_location(ast.Name(id='field',ctx=ast.Load()),n)
  return self.generic_visit(n)
post=FieldReuse().visit(post);exec(compile(ast.fix_missing_locations(ast.Module(body=[post],type_ignores=[])),str(source),'exec'),globals())
def render_field(soft,im,box):return guided(im,inverse_grid(soft.astype(np.float32),{'box':box,'shape':[512,512]},mode='bilinear',outside=0))
def window(hu):return np.rint(normalize_pixels(hu,'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
def check_preflight():
 gate('preflight')
 assert sha_file(A/'stageA_manifest.json')=='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69'
 m=json.loads((A/'stageA_manifest.json').read_text());v=json.loads((AUD/'V2_VERIFICATION.json').read_text());assert v['pass'] and v['max_different_pixels']==0
 for p,h in m['declaration_sha256'].items():assert sha_file(p)==h
 assert sha_file(ROOT/'audit/round16/DECLARED_ADDENDUM_5.md')=='7fc6e856514252de2c91032b0d2094d4ff942be74eac5e5ae8dac51677296a43'
 for n in ['SENSITIVITY_CLARIFICATION','HISTORICAL_AUDIT_COMPLETE']:assert sha_file(AUD/(n+'.json'))==(AUD/(n+'.sha256')).read_text().split()[0]
 hist=json.loads((AUD/'HISTORICAL_AUDIT_COMPLETE.json').read_text());assert hist['TEST']==0 and not hist['test_hits'] and not hist['known_AMOS_history_online_only']
 original_reuse=json.loads((A/'LABEL_USE_LEDGER.json').read_text())['source_reuse'];bound={r['source']:r['source_sha256'] for r in original_reuse.values()}
 for p,h in SOURCES.items():
  if p in bound:assert h==bound[p]
 dictionary=json.loads((ROOT/'audit/round15/LABEL_DICTIONARY.json').read_text());assert dictionary['6']=='liver' and dictionary['1']=='spleen'
 return m

def regression():
 check_preflight();checks=[];reg=json.loads((A/'regression/sample_list.json').read_text())
 with zipfile.ZipFile(ARCH) as z:
  for sample in reg['samples']:
   c=sample['case_id'];fid=sample['fold'];si=sample['slice_row'];zi=sample['z_index'];gate('fast renderer parity '+c);vol,ih=load_archive_vol(z,records[c]);meta=json.loads((CACHE/(c+'.json')).read_text());assert ih==meta['image_member_sha256'];im=window(vol[zi])
   for k in reg['K']:
    with np.load(A/'scores'/f'fold_{fid}'/f'K{k}'/(c+'.npz')) as ar:
     for organ in ORGS:
      field=render_field(ar[organ+'_soft'][si],im,meta['boxes'][si])
      for thr in reg['thresholds']:
       pred=post_guided(field,thr);p=A/'regression'/f'fold_{fid}_{c}_z{zi}_K{k}_{organ}_thr{thr:.2f}.npy';diff=int(np.count_nonzero(pred!=np.load(p)));checks.append(dict(path=str(p),different_pixels=diff));assert diff==0,p
 # Scorer synthetic tests use no real labels.
 rng=np.random.RandomState(20261111);pred=rng.rand(3,8,8)>.6;truth=rng.rand(3,8,8)>.7;cnt=counts_canonical(pred,truth);assert metrics_a(cnt)==metrics_b(cnt)
 atomic(AUD/'SELECTION_RENDERER_PARITY.json',dict(utc=utc(),pass_gate=True,masks=len(checks),max_pixel_difference=max(x['different_pixels'] for x in checks),checks=checks,source_hashes=SOURCES,runner_sha256=sha_file(__file__),labels_opened=0))
 print('RENDERER_PARITY_PASS',len(checks),flush=True)

# Each decode is authorized only in its current outer-training context. No heldout role is permitted here.
def load_training_labels(z,case,fid):
 global ACTIVE_LABEL,ACTIVE_CONTEXT
 assert case in DEV and case not in TEST and case not in folds[str(fid)]
 gate('open training labels '+str(fid)+' '+case)
 ACTIVE_LABEL=LABELS[case];ACTIVE_CONTEXT=dict(case_id=case,outer_fold=fid,role='outer_training',purpose='every-third selection and training-only spleen diagnostic',slice_rows=list(range(0,records[case]['canonical_shape'][0],3)),TEST=False,MRI=False)
 try:blob=z.read(ACTIVE_LABEL)
 finally:ACTIVE_LABEL=None
 nii=nib.Nifti1Image.from_bytes(gzip.decompress(blob));r=records[case]
 assert tuple(nii.shape)==tuple(r['rule']['shape']) and np.allclose(nii.affine,np.asarray(r['rule']['affine_ras']),rtol=0,atol=1e-4)
 labels=to_canonical(np.asarray(nii.dataobj),r['rule']);assert labels.shape==tuple(r['canonical_shape']);assert np.all(np.isin(np.unique(labels),np.arange(16)))
 event(dict(action='label_decoded',member=LABELS[case],sha256=sha_bytes(blob),shape=list(labels.shape),physical_access='full compressed volume decoded; only listed every-third rows used in calculations',**ACTIVE_CONTEXT))
 return labels

def unit(fid,case,m,z):
 out=SCR/'selection_counts'/f'fold_{fid}'/(case+'.json');receipt=out.with_suffix('.sha256')
 if out.exists() and receipt.exists():assert sha_file(out)==receipt.read_text().strip();return json.loads(out.read_text())
 gate('training scoring unit '+str(fid)+' '+case);ts=time.monotonic()
 meta=json.loads((CACHE/(case+'.json')).read_text());vol,ih=load_archive_vol(z,records[case]);assert ih==meta['image_member_sha256']
 # Hash sealed candidate files before any label opens in this unit.
 arrays={}
 for k in KS:
  p=A/'scores'/f'fold_{fid}'/f'K{k}'/(case+'.npz');assert sha_file(p)==m['outputs_sha256'][str(p.relative_to(A))]
  with np.load(p) as ar:arrays[k]={name:ar[name] for name in ['cluster_ids','liver_soft','spleen_soft']}
 labels=load_training_labels(z,case,fid);counts=np.zeros((3,2,7,4),np.int64);conf={k:np.zeros((k,2),np.int64) for k in KS};target_total=0;spleen_slices=0
 for si,zi in enumerate(meta['z_indices']):
  gate('sampled render '+str(fid)+' '+case+' '+str(zi));truths=[labels[zi]==IDS[o] for o in ORGS];im=window(vol[zi]);gt=int(truths[1].sum());target_total+=gt;spleen_slices+=int(gt>0)
  for ki,k in enumerate(KS):
   cluster=inverse_grid(arrays[k]['cluster_ids'][si],{'box':meta['boxes'][si],'shape':[512,512]},mode='nearest',outside=k).astype(np.int32);hist=np.bincount((cluster*2+truths[1].astype(np.int32)).ravel(),minlength=(k+1)*2).reshape(k+1,2);conf[k]+=hist[:k]
   for oi,org in enumerate(ORGS):
    grid=arrays[k][org+'_soft'][si]
    if not np.any(grid):
     n=int(truths[oi].sum());counts[ki,oi,:,2]+=n;counts[ki,oi,:,3]+=512*512-n;continue
    field=render_field(grid,im,meta['boxes'][si])
    for ti,thr in enumerate(THRS):counts[ki,oi,ti]+=counts_canonical(post_guided(field,thr)[None].astype(bool),truths[oi][None])[0]
 d=dict(fold=fid,case_id=case,role='outer_training',z_indices=meta['z_indices'],counts=counts.tolist(),K=list(KS),organs=list(ORGS),thresholds=list(THRS),spleen_cluster_confusion={str(k):v.tolist() for k,v in conf.items()},spleen_gt_pixels=target_total,spleen_bearing_sampled_slices=spleen_slices,seconds=time.monotonic()-ts,runner_sha256=sha_file(__file__))
 atomic(out,d);receipt.write_text(sha_file(out)+'\n');print('TRAIN_CASE_DONE',fid,case,round(d['seconds'],2),flush=True);return d

def oracle_diagnostic(units,k,names):
 # Exhaustive subset readout on training-only native nearest cluster maps; outside crop is background.
 fp=np.array([u['spleen_cluster_confusion'][str(k)] for u in units],np.int64)[:,:,0];tp=np.array([u['spleen_cluster_confusion'][str(k)] for u in units],np.int64)[:,:,1];gt=np.array([u['spleen_gt_pixels'] for u in units]);single=np.divide(tp,gt[:,None]+fp,out=np.ones(tp.shape,float),where=(gt[:,None]+fp)>0);best_single=int(single.mean(0).argmax());best_score=-1;bestmask=0
 for start in range(0,1<<k,1024):
  masks=np.arange(start,min(start+1024,1<<k),dtype=np.uint32);bits=((masks[:,None]>>np.arange(k))&1).astype(np.float64);num=bits@tp.T;den=gt[None,:]+bits@fp.T;scores=np.divide(num,den,out=np.ones(num.shape),where=den>0).mean(1);j=int(scores.argmax())
  if scores[j]>best_score:best_score=float(scores[j]);bestmask=int(masks[j])
 return dict(K=k,scope='outer-training every-third slices; native nearest inverse crop; patient-mean pooled IoU; labels diagnostic only',best_single_cluster=best_single,best_single_iou=float(single.mean(0)[best_single]),best_subset=[c for c in range(k) if bestmask>>c&1],best_subset_iou=best_score,N1=names['N1']['spleen'],N2=names['N2']['spleen'],equals_N1=best_single==names['N1']['spleen'],equals_N2=best_single==names['N2']['spleen'],neither=best_single not in [names['N1']['spleen'],names['N2']['spleen']],spleen_bearing_sampled_slices=sum(u['spleen_bearing_sampled_slices'] for u in units),per_cluster_patient_mean_iou=single.mean(0).tolist())

def select(fid,units):
 values=np.array([[[[metrics_a(np.array(u['counts'][ki][oi][ti])[None])['iou'] for ti in range(7)] for oi in range(2)] for ki in range(3)] for u in units]);means=values.mean(0);candidates=[]
 for ki,k in enumerate(KS):
  for li,lt in enumerate(THRS):
   for si,st in enumerate(THRS):candidates.append(dict(K=k,liver_threshold=lt,spleen_threshold=st,objective=float((means[ki,0,li]+means[ki,1,si])/2),liver_iou=float(means[ki,0,li]),spleen_iou=float(means[ki,1,si]),tie_key=[ki+abs(li-2)+abs(si-2),k,-lt,-st]))
 best=min(candidates,key=lambda c:(-c['objective'],*c['tie_key']));sens=[]
 for ki,k in enumerate(KS):
  for ti,t in enumerate(THRS):sens.append(dict(K=k,liver_threshold=t,objective=float(means[ki,0,ti]),tie_key=[ki+abs(ti-2),k,-t]))
 liver=min(sens,key=lambda c:(-c['objective'],*c['tie_key']));diag=[oracle_diagnostic(units,k,json.loads((A/'naming'/f'fold_{fid}'/f'K{k}'/'naming.json').read_text())) for k in KS]
 result=dict(utc=utc(),fold=fid,training_cases=sorted(DEV-set(folds[str(fid)])),heldout_cases=folds[str(fid)],selection_scope='every third slice; outer-training in-sample selection; heldout OOF scoring later',window=[-150,250],selected=best,liver_only_sensitivity_selected=liver,grid=candidates,liver_only_sensitivity_grid=sens,edge_flags=dict(K=best['K'] in [8,16],liver_threshold=best['liver_threshold'] in [THRS[0],THRS[-1]],spleen_threshold=best['spleen_threshold'] in [THRS[0],THRS[-1]]),spleen_diagnostics=diag,unit_hashes={u['case_id']:sha_file(SCR/'selection_counts'/f'fold_{fid}'/(u['case_id']+'.json')) for u in units},heldout_labels_used_for_this_selection=False,teacher_label_assisted=True,runner_sha256=sha_file(__file__))
 p=AUD/'selections'/f'fold_{fid}.json';assert not p.exists();atomic(p,result);p.with_suffix('.sha256').write_text(sha_file(p)+'\n');print('SELECTION_HASHED',fid,sha_file(p),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['regression','selection']);a=p.parse_args()
 if a.phase=='regression':regression();return
 m=check_preflight();proof=json.loads((AUD/'SELECTION_RENDERER_PARITY.json').read_text());assert proof['pass_gate'] and proof['runner_sha256']==sha_file(__file__)
 atomic(AUD/'SELECTION_LAUNCH.json',dict(utc=utc(),runner_sha256=sha_file(__file__),sources=SOURCES,argv=sys.argv,labels_before_first_launch=0,TEST_labels_allowed=False,MRI_labels_allowed=False))
 with zipfile.ZipFile(ARCH) as z:
  for fid in range(5):
   selected=AUD/'selections'/f'fold_{fid}.json'
   if selected.exists():assert sha_file(selected)==selected.with_suffix('.sha256').read_text().strip();continue
   units=[unit(fid,c,m,z) for c in sorted(DEV-set(folds[str(fid)]))];select(fid,units)
 print('ALL_SELECTIONS_HASHED_NO_HELDOUT_SCORING',flush=True)
if __name__=='__main__':main()
