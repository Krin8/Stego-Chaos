import os,sys
sys.dont_write_bytecode=True
os.environ.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONDONTWRITEBYTECODE='1')
from pathlib import Path
import json,hashlib,datetime,shutil,ast,time
import numpy as np
R=Path(__file__).resolve().parents[2];A=R/'audit/round20';S=Path.home()/'stego_scratch/round20';T=Path.home()/'stego_scratch/round19/teachers';V=Path.home()/'stego_scratch/round16_v2'
S.mkdir(exist_ok=True)
DEV=set((R/'audit/round15/DEVELOPMENT.txt').read_text().split());TEST=set((R/'audit/round15/TEST.txt').read_text().split());assert len(DEV)==128 and not DEV&TEST
FOLDS=json.loads((V/'fold_membership.json').read_text())['folds'];ORGS=['liver','spleen'];IDS=[6,1];THRS=[.50,.40,.30,.25,.20,.15,.10];SEED=20261112
def sha(p):
 p=Path(p)
 if p.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(p))
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def gate(unit):
 free=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),unit=unit,free_GiB=free))+'\n')
 if free<15:raise RuntimeError('STOP below 15 GiB')
def dump(p,d):
 gate('write '+str(p));p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.partial');q.write_text(json.dumps(d,indent=2)+'\n');os.replace(q,p)
def ledger(**kw):
 with (A/'LABEL_ACCESS.jsonl').open('a') as f:f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw))+'\n')
def guard(event,args):
 if event=='socket.connect':raise PermissionError('network forbidden')
 if event=='open' and not isinstance(args[0],int):
  p=Path(os.fsdecode(args[0])).resolve();mode=args[1];fl=args[2];wr=(isinstance(mode,str) and any(x in mode for x in 'wax+')) or (isinstance(fl,int) and fl&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
  if wr and not(p.is_relative_to(A) or p.is_relative_to(S) or str(p)=='/dev/null'):raise PermissionError('outside outputs '+str(p))
  if not wr and p.exists() and p.stat().st_flags&0x40000000:raise PermissionError('ONLINE_ONLY '+str(p))
  if not wr and any(t in str(p).lower() for t in ['/labelstr/','/labelsva/','scoring_masks','/ground/']):raise PermissionError('direct labels forbidden')
sys.addaudithook(guard)
assert sha(A/'DECLARED.md')=='9e03b0a8533dc12bb8e74c20fef387f14efdc856115f425bdf5d29f4429addf7'
def masks(c):
 assert c in DEV and c not in TEST
 with np.load(T/c/'teacher_masks.npz') as z:return np.unpackbits(z['bits'],axis=-1)[...,:512].astype(bool)
def met(co):
 tp,fp,fn=map(int,co);return dict(iou=tp/(tp+fp+fn) if tp+fp+fn else 0.,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
def counts(p,g):
 tp=int(np.count_nonzero(p&g));return [tp,int(p.sum())-tp,int(g.sum())-tp]
def stats(p,g):
 co=counts(p,g);bearing=g.reshape(len(g),-1).any(1);zs=np.flatnonzero(bearing);outside=np.ones(len(g),bool)
 if len(zs):outside[zs[0]:zs[-1]+1]=False
 fpz=p.reshape(len(p),-1).sum(1);fpout=int(fpz[outside].sum())
 return dict(**met(co),counts=co,empty_gt_slices=int((~bearing).sum()),empty_gt_fp_pixels=int(fpz[~bearing].sum()),empty_gt_fp_slices=int((fpz[~bearing]>0).sum()),outside_range_fp=fpout,outside_range_fp_share=fpout/co[1] if co[1] else 0.,empty_prediction_slices=int((fpz==0).sum()),empty_case=not bool(p.any()))
def reuse(path,names,namespace):
 for node in ast.parse(path.read_text()).body:
  if isinstance(node,ast.FunctionDef) and node.name in names:exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
