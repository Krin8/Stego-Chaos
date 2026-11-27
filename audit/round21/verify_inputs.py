import json,hashlib,shutil,datetime
from pathlib import Path
A=Path(__file__).resolve().parent;R=A.parents[1];S=Path.home()/'stego_scratch/round21';S.mkdir(parents=True,exist_ok=True)
def sha(p):
 p=Path(p)
 if p.stat().st_flags&0x40000000:raise RuntimeError('ONLINE_ONLY '+str(p))
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def gate(unit):
 free=shutil.disk_usage(S).free/2**30
 with (A/'FREE_SPACE.jsonl').open('a') as f:f.write(json.dumps(dict(unit=unit,free_GiB=free,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
 if free<15:raise RuntimeError('STOP below15GiB')
assert sha(A/'DECLARED.md')==(A/'DECLARED.sha256').read_text().split()[0]
dev=set((R/'audit/round15/DEVELOPMENT.txt').read_text().split());test=set((R/'audit/round15/TEST.txt').read_text().split());assert not dev&test
inputs={}
for rnd,manifest,expected,sub in [('round19','TEACHER_MANIFEST.json','0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58','teachers'),('round20','CLEANUP_MANIFEST.json','974d274a42d3b2e69039ac72d6c76131101ac9a48af91d893d2f9f7ba250ef72','cleanup')]:
 p=R/'audit'/rnd/manifest;assert sha(p)==expected;inputs[str(p)]=expected;m=json.loads(p.read_text());assert set(m['units'])==dev
 for i,(c,h) in enumerate(m['units'].items()):
  gate(rnd+' '+c);p=Path.home()/'stego_scratch'/rnd/sub/c/'UNIT_SEAL.json';assert sha(p)==h;inputs[str(p)]=h;u=json.loads(p.read_text())
  for n,v in u['files'].items():
   q=p.parent/n;assert sha(q)==v;inputs[str(q)]=v
  print('VERIFIED',rnd,i+1,c,flush=True)
base=Path.home()/'stego_scratch/round18/v12_features';m=json.loads((base/'MANIFEST.json').read_text());inputs[str(base/'MANIFEST.json')]=sha(base/'MANIFEST.json')
for c in sorted(dev):
 gate('V12 '+c);n='whole/'+c+'.npy';p=base/n;assert sha(p)==m['files'][n];inputs[str(p)]=m['files'][n];print('V12',c,flush=True)
(A/'INPUT_VERIFICATION.json').write_text(json.dumps(dict(inputs=inputs,DEV_cases=len(dev),label_opens=0,TEST=0,MRI=0,declaration_sha256=sha(A/'DECLARED.md')),indent=2)+'\n');print('INPUTS_VERIFIED',flush=True)
