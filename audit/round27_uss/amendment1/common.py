from pathlib import Path
import sys,time,hashlib,json,shutil,os
out=Path(__file__).resolve().parent;root=out.parents[2];scratch=Path.home()/'stego_scratch/round27'
sys.path.insert(0,str(root));sys.path.insert(0,str(root/'audit/round24/stageb_v3'))
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 p=Path(p)
 if p.stat().st_flags & 0x40000000:raise RuntimeError('online-only '+str(p))
 with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def gate(unit):
 free=shutil.disk_usage(scratch).free/2**30
 with (out/'RESOURCES.jsonl').open('a') as file:print(json.dumps(dict(unit=unit,free_GiB=free,time=time.time())),file=file)
 if free<15 or time.time()-(out/'LAUNCH.md').stat().st_mtime>=26*3600:raise RuntimeError('Resource limit at '+unit)
def save(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);t=p.with_suffix('.partial');t.write_text(json.dumps(x,sort_keys=True)+'\n');t.replace(p)
def check(p,h):assert sha(p)==h,p
def validated():
 p=read(out/'PARITY_W.json');assert len(p)==5 and all(v['unequal_float32_words']==0 and v['sample_ids_match'] and v['sample_match'] for v in p)
def read_boundary():
 cases=sorted((root/'audit/round15/DEVELOPMENT.txt').read_text().split())
 folds=read(scratch.parent/'round16_v2/fold_membership.json')['folds']
 assert len(cases)==128 and set(cases)=={c for cs in folds.values() for c in cs}
 assert not(set(cases)&set((root/'audit/round15/TEST.txt').read_text().split()))
 return cases,folds
cases,folds=read_boundary()
features=('B12','B11','V12','P1');ks=(16,32,48)
