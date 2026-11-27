"""Isolated Round 26 replay of the imported Round 24 head-off fit and CPU assignment."""
from pathlib import Path
import json,hashlib,shutil,sys,time,os
out=Path(__file__).resolve().parent
root=out.parents[1];sys.path.insert(0,str(root))
scratch=Path.home()/'stego_scratch/round26'
def h(p):
 p=Path(p)
 if p.stat().st_flags & 0x40000000: raise RuntimeError('online-only '+str(p))
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(n,j):(out/n).write_text(json.dumps(j,indent=2)+'\n')
def gate(unit):
 free=shutil.disk_usage(scratch).free/2**30
 with (out/'SPACE.jsonl').open('a') as f:print(json.dumps(dict(unit=unit,free_GiB=free,epoch=time.time())),file=f)
 if free<15 or time.time()-(out/'DECLARED.md').stat().st_mtime>=86400:raise RuntimeError('disk/time gate '+unit)
 return free
def check(p,expected):
 if h(p)!=expected:raise RuntimeError('SHA mismatch '+str(p))
check(out/'DECLARED.md',(out/'DECLARED.sha256').read_text().split()[0])
if shutil.disk_usage(scratch.parent).free<15*2**30:raise RuntimeError('scratch floor')
scratch.mkdir(exist_ok=True)
gate('verify v3 seal')
A=root/'audit/round24/stagea_rerun_v3'
seal=A/'STAGEA_V3_SEAL.json'
check(seal,'bc88746c7cb95745bd1e1464fb089c46bbea4f7e16fe31ea69936058eefde84d')
for p,v in read(seal)['sha256'].items():check(p,v)
from audit.round24 import candidate_fit as fit,cluster_map_readout as maps
from torch.nn import functional as F
import numpy as np,torch
fit.SNAPS=(0,);fit.KS=(48,);fit.SCR_OUT=scratch/'fits';fit.AUD_OUT=out/'fit_indexes';fit.gate=gate;fit.base.gate=gate
fit.AUD_OUT.mkdir(exist_ok=True)
old=fit.SCR/'candidate_fits'
for c in fit.base.DEV:
 for p in (fit.base.B/f'{c}.npy',fit.base.B/f'{c}.json',fit.base.B/f'{c}_body.npy',fit.base.IMAGE_CACHE/f'{c}.npy'):
  if p.stat().st_flags & 0x40000000:raise RuntimeError('online-only '+str(p))
assert set(fit.base.DEV).isdisjoint(set((root/'audit/round15/TEST.txt').read_text().split()))
# The original loader's branch uses only local image caches, verified present above.
def window(c,meta):
 assert c in fit.base.DEV
 return np.load(fit.base.IMAGE_CACHE/f'{c}.npy',mmap_mode='r')
fit.base.ensure_windowed=window
for var in ('TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME'):
 os.environ[var]=str(scratch)
manifest=read(A/'ROUND24_AMENDMENT_4_HARD_MAPS_PARTIAL_MANIFEST.json')
summary=[]
for fold in range(5):
 gate(f'K48 parity fold {fold}')
 unit=next(x for x in manifest['units'] if x['fold']==fold and x['arm']=='W')
 check(unit['index_path'],unit['index_sha256'])
 refs={r['case']:r for r in read(unit['index_path'])['maps'] if r['snapshot']==0 and r['K']==48}
 assert set(refs)==set(fit.base.DEV)
 baseline=old/f'fold_{fold}/W/batch0000';ref=read(baseline/'K48_fit.json')
 check(baseline/'K48_centers.npy',ref['centers_sha256'])
 assert all(r['center_sha256']==ref['centers_sha256'] for r in refs.values())
 fit.fit_unit('W',fold)
 new=fit.SCR_OUT/f'fold_{fold}/W/batch0000'
 rec=read(new/'K48_fit.json')
 x=np.load(new/'K48_centers.npy');y=np.load(baseline/'K48_centers.npy')
 result=dict(fold=fold,fit_seconds=rec['fit_seconds'],sample_ids_match=rec['sample_ids_sha256']==ref['sample_ids_sha256'],sample_match=rec['sample_sha256']==ref['sample_sha256'],ref_center_sha256=ref['centers_sha256'],new_center_sha256=h(new/'K48_centers.npy'),unequal_float32_words=int(np.count_nonzero(x.view('uint32')!=y.view('uint32'))),max_abs_center_difference=float(np.abs(x-y).max()),maps_matched=0,device_for_sample='mps' if torch.backends.mps.is_available() else 'cpu',original_fit_code_sha256=h(fit.__file__),seed=rec['seed'])
 summary.append(result);save('PARITY_W.json',summary)
 if result['unequal_float32_words'] or not result['sample_ids_match'] or not result['sample_match']:raise RuntimeError('K=48 fit parity failed '+str(result))
 for c,r in sorted(refs.items()):
  gate(f'K48 hard map {fold}/{c}')
  check(r['map_path'],r['map_sha256'])
  _,tokens=fit.base.load_case('W',c);parts=[]
  for i in range(0,len(tokens),8):
   batch=torch.from_numpy(np.stack([np.asarray(v,np.float32).reshape(28,28,768).transpose(2,0,1).copy() for v in tokens[i:i+8]]))
   code=F.normalize(batch,dim=1).numpy().transpose(0,2,3,1).astype(np.float32,copy=True)
   parts.append(maps.kmeans_assign(code.reshape(-1,768),x).reshape(-1,784))
  pred=np.concatenate(parts);gold=np.load(r['map_path'])
  if not np.array_equal(pred,gold):
   result.update(first_failing_case=c,mismatched_patches=int(np.count_nonzero(pred!=gold)),total_patches=int(gold.size))
   save('PARITY_W.json',summary);raise RuntimeError('hard-map parity failed '+str(result))
  result['maps_matched']+=1
 save('PARITY_W.json',summary)
