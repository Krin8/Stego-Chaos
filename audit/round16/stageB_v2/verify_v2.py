"""Verify v2 and replay regression without any label access or prior writes."""
import os,sys
from pathlib import Path
sys.dont_write_bytecode=True
R=Path.cwd();A=R/'audit/round16/stageB_v2';S=Path.home()/'stego_scratch/round16/stageB_v2';V=Path.home()/'stego_scratch/round16_v2';O=V/'stageA'
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',TMPDIR=str(S),PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(S/'mpl'),XDG_CACHE_HOME=str(S/'cache'))
import json,hashlib,datetime,shutil,ast,zipfile,gzip
READS=set()
def guard(event,args):
 if event=='socket.connect':raise PermissionError('No network')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];flags=args[2];wr=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or (isinstance(flags,int) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if wr:
   if not(p.is_relative_to(A) or p.is_relative_to(S) or str(p)=='/dev/null'):raise PermissionError('Prior artifact write blocked '+str(p))
  else:
   low=str(p).lower()
   if '/labelstr/' in low or '/labelsva/' in low or '/labels/' in low or '/ground/' in low or 'scoring_masks' in low or p.name.endswith('_labels.npy'):raise PermissionError('Labels closed '+str(p))
   if p.exists() and getattr(p.stat(),'st_flags',0)&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
   READS.add(str(p))
sys.addaudithook(guard)
def gate(unit):
 free=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'unit':unit,'free_GiB':free})+'\n')
 if free<15:raise RuntimeError('STOP disk below15GiB')
def sha_file(p):
 gate('hash '+str(p));h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def dump(name,x):gate('write '+name);(A/name).write_text(json.dumps(x,indent=2)+'\n')
expected='9b58ddcd913f6bfc4ee42b6d5799568eef909b9e6cbf94f86009d847a5866b69';assert sha_file(O/'stageA_manifest.json')==expected
m=json.loads((O/'stageA_manifest.json').read_text())
for p,h in m['declaration_sha256'].items():assert sha_file(p)==h,p
for p,h in m['source_sha256'].items():assert sha_file(p)==h,p
for rel,h in m['outputs_sha256'].items():assert sha_file(O/rel)==h,rel
for p,h in m['feature_outputs_sha256'].items():assert sha_file(p)==h,p
assert sha_file(V/'features_third/ALL_DEV_CASES.json')==m['feature_manifest_sha256']
assert sha_file(V/'fold_membership.json')==m['fold_manifest_sha256']
assert sha_file(R/'audit/round16/stageA_v2/resumed_parity/ALL_GATES_PASS.json')==m['parity_gate_sha256']
# Reused source-file digests are bound through the sealed ledger.
ledger=json.loads((O/'LABEL_USE_LEDGER.json').read_text());sources={x['source']:x['source_sha256'] for x in ledger['source_reuse'].values()}
for p,h in sources.items():assert sha_file(p)==h,p
print('ALL_HASHES_VERIFIED',len(m['outputs_sha256']),len(m['feature_outputs_sha256']),flush=True)
import numpy as np,torch,nibabel as nib
import torch.nn.functional as F
from scipy import ndimage as ndi
sys.path.insert(0,str(R/'src'))
from chaos_preprocessing import normalize_pixels
torch.set_num_threads(2)
reused={}
def reuse(path,names):
 tree=ast.parse(path.read_text())
 for name in names:
  n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name);exec(compile(ast.Module(body=[n],type_ignores=[]),str(path),'exec'),globals());reused[name]={'source':str(path),'line':n.lineno,'source_sha256':sha_file(path)}
reuse(R/'audit/round13/geometry.py',['to_canonical'])
reuse(R/'audit/final_pipeline_n3/segment_ct.py',['inverse_grid','guided','largest'])
reuse(R/'audit/round16/stageA_support/stageA_run.py',['load_archive_vol','render_f1'])
records=json.loads((R/'audit/round13/HEADER_CENSUS.json').read_text())['records'];dev=set(m['development_case_ids']) if 'development_case_ids' in m else set(sum(m['folds'].values(),[]));by={r['case_id']:r for r in records if r['case_id'] in dev};assert len(by)==128
reg=json.loads((O/'regression/sample_list.json').read_text());allowed={by[r['case_id']]['source_zip_member'] for r in reg['samples']};oldopen=zipfile.ZipFile.open
ARCH=R/'external_data/amos22/amos22.zip'
def zipopen(self,name,mode='r',*args,**kw):
 member=name.filename if isinstance(name,zipfile.ZipInfo) else str(name);p=Path(self.filename).resolve()
 if mode!='r':raise PermissionError('Archive writes prohibited')
 if p==ARCH and member not in allowed:raise PermissionError('External member blocked '+member)
 if p!=ARCH and not(p.is_relative_to(O/'scores') and member in ['liver_soft.npy','spleen_soft.npy','cluster_ids.npy']):raise PermissionError('Unknown archive member '+member)
 return oldopen(self,name,mode,*args,**kw)
zipfile.ZipFile.open=zipopen
checks=[]
with zipfile.ZipFile(ARCH) as z:
 for sample in reg['samples']:
  case=sample['case_id'];fid=sample['fold'];si=sample['slice_row'];zi=sample['z_index'];gate('regression '+case);vol,image_hash=load_archive_vol(z,by[case]);meta=json.loads((V/'features_third'/f'{case}.json').read_text());assert image_hash==meta['image_member_sha256'];im=np.rint(normalize_pixels(vol[zi],'CT',1,0,(-150,250))*65535).astype(np.uint16).astype(np.float32)/65535.
  for k in reg['K']:
   with np.load(O/'scores'/f'fold_{fid}'/f'K{k}'/f'{case}.npz',allow_pickle=False) as grids:
    for organ in reg['organs']:
     for threshold in reg['thresholds']:
      p=O/'regression'/f'fold_{fid}_{case}_z{zi}_K{k}_{organ}_thr{threshold:.2f}.npy';got=render_f1(grids[organ+'_soft'][si],im,meta['boxes'][si],threshold);different=int(np.count_nonzero(got!=np.load(p,allow_pickle=False)));checks.append({'path':str(p),'different_pixels':different});assert different==0,str(p)
  print('REGRESSION_VERIFIED',case,flush=True)
assert len(checks)==90
dump('V2_VERIFICATION.json',{'pass':True,'v2_manifest_sha256':expected,'verified_outputs':len(m['outputs_sha256']),'verified_feature_files':len(m['feature_outputs_sha256']),'declarations':m['declaration_sha256'],'regression_masks':90,'max_different_pixels':max(r['different_pixels'] for r in checks),'checks':checks,'source_reuse':reused,'label_opens':{'DEV':0,'TEST':0,'MRI':0},'stage_b_selection_started':False,'producer':__file__});dump('VERIFICATION_READS.json',sorted(READS));print('PASS_V2_VERIFICATION',flush=True)
