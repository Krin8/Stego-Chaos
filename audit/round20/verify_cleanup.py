from common import *
p=A/'CLEANUP_MANIFEST.json';h=sha(p);assert h==(A/'CLEANUP_MANIFEST.sha256').read_text().split()[0]
m=json.loads(p.read_text());assert set(m['units'])==DEV
assert m['declaration_sha256']==sha(A/'DECLARED.md')
assert sha(A/'build_cleanup.py')==m['script_sha256']
assert sha(R/'audit/round19/TEACHER_MANIFEST.json')==m['source_manifest_sha256']
for i,(c,ch) in enumerate(m['units'].items()):
 gate('verify cleanup '+c);p=S/'cleanup'/c/'UNIT_SEAL.json';assert sha(p)==ch
 u=json.loads(p.read_text())
 for name,v in u['files'].items():assert sha(p.parent/name)==v,(c,name)
 print('VERIFIED',i+1,c,flush=True)
dump(A/'CLEANUP_VERIFIED.json',dict(manifest_sha256=h,cases=len(DEV),labels_opened=0))
