from common import *
R=guard(labels=False)
assert (OUT/'IMAGE_ONLY_INSPECTION.md').exists()
for seq in ['T1DUAL','T2SPIR']:
 m=read(OUT/seq/'stageA_complete.json');assert m['script_sha256']==sha(OUT/'stage_a.py');assert m['common_sha256']==sha(OUT/'common.py')
 for p,h in read(OUT/seq/'checks.json')['verified'].items():assert sha(p)==h,p
files={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and not any(x in p.parts for x in ['.cache','mpl','__pycache__']) and not p.name.endswith('.log')}
dump(OUT/'STAGE_A_SEAL.json',dict(timestamp=now(),declaration_sha256=sha(OUT/'DECLARED.md'),labels_read=False,files=files))
print('SEALED',sha(OUT/'STAGE_A_SEAL.json'),len(files))
