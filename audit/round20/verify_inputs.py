import json,hashlib,datetime,shutil
from pathlib import Path
A=Path(__file__).resolve().parent;ROOT=A.parents[1];S=Path.home()/'stego_scratch/round19/teachers'
def sha(p):
 p=Path(p)
 if p.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(p))
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
p=ROOT/'audit/round19/TEACHER_MANIFEST.json';mh=sha(p);assert mh=='0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58'
m=json.loads(p.read_text());dev=set((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split());assert set(m['units'])==dev
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'manifest_sha256':mh,'units':{},'labels_opened':0,'TEST':0,'MRI':0,'free_GiB':shutil.disk_usage(S).free/2**30}
for c,h in m['units'].items():
 assert shutil.disk_usage(S).free/2**30>=15
 p=S/c/'UNIT_SEAL.json';assert sha(p)==h,(c,'unit');u=json.loads(p.read_text());assert c not in u['configuration']['training_cases']
 for n,v in u['files'].items():assert sha(p.parent/n)==v,(c,n)
 out['units'][c]={'receipt_sha256':h,'slices':u['slices']}
(A/'INPUT_VERIFICATION.json').write_text(json.dumps(out,indent=2)+'\n')
print('VERIFIED',len(out['units']),'cases',sum(x['slices'] for x in out['units'].values()),'slices',flush=True)
